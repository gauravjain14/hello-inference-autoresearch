"""Where a fixed-benchmark load's time went, from its own records, and how two loads differ (the owner, 2026-12-03 16:50:
rank the gaps to vLLM in milliseconds per output token, with measured numbers, to decide what every lane works on).
Started by the benchmark lane before the 16:46 kill (an untracked file in autoresearch-claude-fbrun2); finished here.

Input: one load's harness files (aiperf_artifacts: profile_export.jsonl, and server_metrics_export.json when the server's
/metrics was read). Only the measured (profiling) requests count. Every number says where it comes from:

  per output token   a request's reply time after its first token, (request_latency - TTFT), spread over its
                     output tokens after the first; summed over requests (each token counts once)
  steady / stalled   the reply time split chunk by chunk (inter_chunk_latency: one chunk per engine step that emitted
                     tokens): a chunk gap above STALL_X times the request's own median gap is "stopped behind other
                     work" for the part above it; the rest is "steady". A stop is "behind a prompt" when some other
                     measured request was reading its prompt (between its start and its first token) at that moment
  step at a batch    the median chunk gap while B requests were decoding (B = requests between their first token and
                     their end), and the output tokens per chunk: the decode step time at the batch in flight, as the
                     client sees it
  TTFT parts         client side: request sent -> acknowledged (http); the server's own queue time and prompt time when
                     its metrics have them (vLLM: request_queue_time / request_prefill_time; ours: queue_time), the rest
                     of TTFT unattributed
  in flight          requests between their start and end, sampled every SAMPLE_S of the measured window: decoding
                     (after their first token) and reading a prompt (before it), and per 10 minutes
  server             prefix-cache hit rate and acceptance length (arc.agentx_metrics.server_numbers), and each
                     engine's own time counters when it exports them

  /home/gaurav/anaconda3/bin/python -m arc.time_accounting OURS_ARTIFACTS GPUS REF_ARTIFACTS GPUS [--out FILE]
"""
from __future__ import annotations

import argparse
import bisect
import json
import statistics as st
from pathlib import Path

STALL_X = 2.0  # a chunk gap above STALL_X times the request's median gap counts as stopped, for the part above it
SAMPLE_S = 0.5
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
DEPTHS = (2_000, 8_000, 32_000, 128_000)  # context held, decode buckets: 0-2k, 2k-8k, 8k-32k, 32k-128k, above


def records(art: Path) -> list[dict]:
    """The measured requests of one load (benchmark_phase profiling), each as start/first/end (s), lengths, gaps (ms)."""
    out = []
    with open(Path(art) / "profile_export.jsonl") as f:
        for line in f:
            r = json.loads(line)
            md, m = r.get("metadata") or {}, r.get("metrics") or {}
            if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"):
                continue
            val = lambda k: (m.get(k) or {}).get("value")  # noqa: E731
            if val("time_to_first_token") is None or val("request_latency") is None:
                continue
            start = md["request_start_ns"] / 1e9
            cached = val("usage_prompt_cache_read_tokens")
            out.append({"start": start, "ack": (md.get("request_ack_ns") or md["request_start_ns"]) / 1e9,
                        "first": start + val("time_to_first_token") / 1e3, "end": md["request_end_ns"] / 1e9,
                        "ttft_ms": val("time_to_first_token"), "latency_ms": val("request_latency"),
                        "osl": int(val("output_sequence_length") or 0), "isl": int(val("input_sequence_length") or 0),
                        "gaps": list(val("inter_chunk_latency") or []), "id": md.get("x_request_id"),
                        "cached": None if cached is None else int(cached)})
    return out


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def _bucket(x: float, edges=BATCHES) -> int:
    """The first edge at or above x (a batch of 3 counts under 4); the last edge for anything above."""
    i = bisect.bisect_left(edges, x)
    return edges[min(i, len(edges) - 1)]


class Timeline:
    """Who was decoding and who was reading a prompt, at any moment of the window (event sweep, exact)."""

    def __init__(self, rs: list[dict]):
        ev = []
        for i, r in enumerate(rs):
            ev += [(r["start"], 0, i), (r["first"], 1, i), (r["end"], 2, i)]
        ev.sort()
        self.rs, self.t = rs, [e[0] for e in ev]
        self.state: list[tuple[frozenset, frozenset]] = []
        dec, pre = set(), set()
        for _, kind, i in ev:
            if kind == 0:
                pre.add(i)
            elif kind == 1:
                pre.discard(i)
                dec.add(i)
            else:
                dec.discard(i)
                pre.discard(i)
            self.state.append((frozenset(dec), frozenset(pre)))

    def at(self, t: float) -> tuple[frozenset, frozenset]:
        k = bisect.bisect_right(self.t, t) - 1
        return self.state[k] if k >= 0 else (frozenset(), frozenset())


def _chunks(r: dict):
    """(time, gap ms) of each chunk after the first token: arrival times rebuilt from the gaps."""
    t = r["first"]
    for g in r["gaps"]:
        t += g / 1e3
        yield t, g


def account(art: Path, gpus: int, label: str = "") -> dict:
    """The load's time accounting (module docstring), every number measured from its files."""
    rs = records(art)
    if not rs:
        return {"label": label, "error": f"no measured requests in {art}"}
    tl = Timeline(rs)
    toks = sum(max(0, r["osl"] - 1) for r in rs)
    reply_ms = sum(r["latency_ms"] - r["ttft_ms"] for r in rs if r["osl"] > 1)
    steady = stall = stall_prompt = 0.0
    chunks = 0
    by_batch: dict[int, list[float]] = {}
    for i, r in enumerate(rs):
        g = r["gaps"]
        if not g:
            continue
        base = st.median(g)
        chunks += len(g)
        for t, x in _chunks(r):
            over = max(0.0, x - STALL_X * base)
            stall += over
            steady += x - over
            dec, pre = tl.at(t - x / 2e3)  # the middle of the gap: who else was there while this request waited
            if over and (pre - {i}):
                stall_prompt += over
            by_batch.setdefault(_bucket(len(dec)), []).append(x)
    t0, t1 = min(r["start"] for r in rs), max(r["end"] for r in rs)
    dec_n, pre_n, series = [], [], {}
    for n in range(int((t1 - t0) / SAMPLE_S) + 1):  # a count, never an open loop
        t = t0 + n * SAMPLE_S
        d, p = tl.at(t)
        dec_n.append(len(d))
        pre_n.append(len(p))
        series.setdefault(int((t - t0) // 600), []).append(len(d))
    ttft = [r["ttft_ms"] for r in rs]
    out_toks = sum(r["osl"] for r in rs)
    srv = server(Path(art))
    out = {
        "label": label, "requests": len(rs), "output_tokens_after_first": toks, "output_tokens": out_toks,
        "input_tokens": sum(r["isl"] for r in rs), "window_s": round(t1 - t0, 1),
        "ms_per_output_token": round(reply_ms / toks, 3) if toks else None,
        "steady_ms_per_token": round(steady / toks, 3) if toks else None,
        "stalled_ms_per_token": round(stall / toks, 3) if toks else None,
        "stalled_behind_a_prompt_ms_per_token": round(stall_prompt / toks, 3) if toks else None,
        "stalled_otherwise_ms_per_token": round((stall - stall_prompt) / toks, 3) if toks else None,
        "chunk_gap_p50_ms": round(st.median([x for r in rs for x in r["gaps"]]), 2) if chunks else None,
        "tokens_per_chunk": round(toks / chunks, 3) if chunks else None,
        "step_ms_at_batch": {str(b): {"chunks": len(v), "p50_ms": round(st.median(v), 2),
                                      "p90_ms": round(_pct(v, 0.9), 2)} for b, v in sorted(by_batch.items())},
        "ttft_ms": {"mean": round(st.mean(ttft), 1), "p50": round(_pct(ttft, 0.5), 1), "p90": round(_pct(ttft, 0.9), 1)},
        "ttft_ms_per_output_token": round(sum(ttft) / max(1, out_toks), 3),
        "ttft_parts_ms_mean": _ttft_parts(rs, srv),
        "in_flight_decoding": {"mean": round(st.mean(dec_n), 2), "p10": _pct(dec_n, 0.1), "p50": _pct(dec_n, 0.5),
                               "p90": _pct(dec_n, 0.9)},
        "in_flight_reading_prompt": {"mean": round(st.mean(pre_n), 2), "p50": _pct(pre_n, 0.5), "p90": _pct(pre_n, 0.9)},
        "decoding_per_10_min": [round(st.mean(v), 2) for _, v in sorted(series.items())],
        "output_tok_s_per_gpu": round(out_toks / (t1 - t0) / gpus, 1),
        "total_tok_s_per_gpu": round(sum(r["osl"] + r["isl"] for r in rs) / (t1 - t0) / gpus, 1),
        "source": str(art), "server": srv,
    }
    out["measured"] = measured(Path(art), rs)
    return out


def _ttft_parts(rs: list[dict], srv: dict) -> dict:
    ack = st.mean((r["ack"] - r["start"]) * 1e3 for r in rs)
    ttft = st.mean(r["ttft_ms"] for r in rs)
    q = srv.get("queue_s_mean")
    p = srv.get("prefill_s_mean")
    parts = {"ttft": round(ttft, 1), "http_ack": round(ack, 1),
             "server_queue": round(q * 1e3, 1) if q is not None else "not measured",
             "server_prompt": round(p * 1e3, 1) if p is not None else "not measured"}
    known = ack + (q or 0) * 1e3 + (p or 0) * 1e3
    parts["unattributed"] = round(ttft - known, 1)
    return parts


# the server's own counters: (name, how) for each engine; histograms give their mean, counters their total
SERVER = {"vllm": {"queue_s_mean": "vllm:request_queue_time_seconds", "prefill_s_mean": "vllm:request_prefill_time_seconds",
                   "decode_s_mean": "vllm:request_decode_time_seconds", "running_mean": "vllm:num_requests_running",
                   "waiting_mean": "vllm:num_requests_waiting"},
          "resin": {"queue_s_mean": "queue_time_seconds", "forward_s_total": "forward_execution_seconds",
                    "idle_s_total": "scheduler_idle_seconds_total", "dp_sync_wait_s_mean": "dp_attention_sync_wait_seconds"}}


def server(art: Path) -> dict:
    """The server's own numbers over the measured window, when aiperf read its /metrics: cache hit rate and acceptance
    length (arc.agentx_metrics), and its time counters (SERVER)."""
    from arc import agentx_metrics
    try:
        metrics, f = agentx_metrics.export_metrics(art)   # the JSON export, else the CSV one (the JSON is rarely pulled back)
        if metrics is None:
            return {"read": False}
        out = {"read": True, "file": f, **agentx_metrics.server_numbers(art)}
    except Exception as e:  # noqa: BLE001
        return {"read": False, "error": f"{type(e).__name__}: {e}"[:200]}
    for engine, names in SERVER.items():
        for key, name in names.items():
            m = _find(metrics, name)
            if m is None:
                continue
            series = m.get("series") or []
            if m.get("type") == "histogram":
                c = sum((s.get("stats") or {}).get("count") or 0 for s in series)
                sm = sum((s.get("stats") or {}).get("sum") or 0 for s in series)
                out[key] = round(sm / c, 4) if c else None
            elif m.get("type") == "gauge":
                out[key] = round(sum((s.get("stats") or {}).get("avg") or 0 for s in series), 3)
            else:  # a counter: its total, by label when it has one (forward time by category)
                by = {json.dumps({k: v for k, v in (s.get("labels") or {}).items()
                                  if k not in ("endpoint_url", "model_name", "engine")}, sort_keys=True):
                      (s.get("stats") or {}).get("total") for s in series}
                out[key] = by if len(by) > 1 else next(iter(by.values()), None)
            out.setdefault("server_engine", engine)
    return out


def _find(metrics: dict, name: str) -> dict | None:
    names = list(dict.fromkeys((name, name.removesuffix("_total"))))   # aiperf drops a counter's _total suffix
    for match in (lambda k, n: k == n, lambda k, n: k.endswith(":" + n), lambda k, n: k.endswith("_" + n)):
        for n in names:   # the exact name first, then an engine's own prefix (resin:queue_time_seconds), and only then a
            for k, v in metrics.items():   # longer name ending in it: resin:http_queue_time_seconds is not the queue time
                if match(k, n):
                    return v
    return None


# ---- the server's side, from the capture files (infra/launcher/step_recorder.py, vllm_app._OtlpReceiver) ----------
def _lines(path: Path):
    with open(path) as fh:
        for line in fh:
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def _dist(xs: list[float]) -> dict | None:
    return {"n": len(xs), "mean": round(st.mean(xs), 2), "p50": round(_pct(xs, 0.5), 2),
            "p90": round(_pct(xs, 0.9), 2)} if xs else None


def _nm(why: str) -> dict:
    return {"not_measured": why}


def measured(art: Path, rs: list[dict]) -> dict:
    """Every server-side term the load's files measure, each with its source; the others "not measured" with the reason.
    A term listed as not measured may not be given a cause in any report (cause_allowed False)."""
    load = art.parent.parent if art.name == "aiperf_artifacts" else art
    terms: dict = {}
    # cached tokens per request (both engines: the response's usage, as aiperf recorded it)
    have = [r for r in rs if r.get("cached") is not None and r["isl"]]
    if have:
        hit = [r["cached"] / r["isl"] for r in have]
        terms["cached_tokens_per_request"] = {
            "source": str(art / "profile_export.jsonl"), "requests": len(have), "of": len(rs),
            "hit_rate": {"p10": round(_pct(hit, .1), 3), "p50": round(_pct(hit, .5), 3), "p90": round(_pct(hit, .9), 3),
                         "below_0.5": round(sum(h < .5 for h in hit) / len(hit), 3)},
            "token_weighted": round(sum(r["cached"] for r in have) / sum(r["isl"] for r in have), 4)}
    else:
        terms["cached_tokens_per_request"] = _nm("the server's responses carried no cached-token count")
    # ours: the engine's request log and the runner's step records
    reqs = sorted(load.rglob("capture/requests-rank*.jsonl"))
    steps = sorted(load.rglob("capture/steps-rank*.jsonl"))
    if reqs:
        admit = [x for f in reqs for x in _lines(f) if x.get("event") == "admit"]
        finish = {x.get("request_id"): x for f in reqs for x in _lines(f) if x.get("event") == "finish"}
        q = [float(x["queue_ms"]) for x in admit if x.get("queue_ms") is not None]
        terms["server_queue_ms"] = {"source": [str(f) for f in reqs], **(_dist(q) or {})}
        pre = [float(f["ttft_ms"]) - float(a["queue_ms"]) for a in admit if (f := finish.get(a.get("request_id")))
               and f.get("ttft_ms") is not None and a.get("queue_ms") is not None]
        terms["server_ttft_after_queue_ms"] = {"source": [str(f) for f in reqs], "what": "TTFT at the server minus its "
                                               "queue time: prompt read plus waiting behind other steps", **(_dist(pre) or {})}
    if steps:
        terms.update(_steps(steps))
    # vLLM: per-request spans (Python frontend), else the 1-second /metrics histograms
    spans = load / "spans.jsonl"
    if spans.exists():
        att = [x.get("attributes") or {} for x in _lines(spans)]
        for key, name in (("server_queue_ms", "gen_ai.latency.time_in_queue"),
                          ("server_prompt_ms", "gen_ai.latency.time_in_model_prefill"),
                          ("server_decode_ms", "gen_ai.latency.time_in_model_decode")):
            v = [float(a[name]) * 1e3 for a in att if a.get(name) is not None]
            if v:
                terms[key] = {"source": str(spans), "per": "request (vLLM span)", **_dist(v)}
    srv = server(art)
    for key, name in PROXY:  # where nothing is per request (vLLM's Rust frontend has no spans): its own histograms
        if key not in terms and (h := histogram_proxy(art, name)) is not None:
            terms[key] = h
    terms.update(phase_time(art, srv))
    for key in ("server_queue_ms", "server_prompt_ms", "decode_step_ms_by_shape", "gpu_busy_share"):
        terms.setdefault(key, _nm({"server_queue_ms": "no request log, no spans, no queue histogram",
                                   "server_prompt_ms": "no spans and no prefill histogram (ours: see server_ttft_after_queue_ms)",
                                   "decode_step_ms_by_shape": "no step records",
                                   "gpu_busy_share": "no step records with GPU events"}[key]))
    for key in ("cache_hit_rate", "acceptance_length"):
        terms[key] = ({"source": srv.get("cache_hit_source" if key == "cache_hit_rate" else "acceptance_source"),
                       "value": srv[key]} if srv.get(key) is not None else
                      _nm("the server's metrics export is not among the load's files" if not srv.get("read")
                          else "the server exports no such counter"))
    for t in terms.values():
        t["cause_allowed"] = "not_measured" not in t
    return terms


def phase_time(art: Path, srv: dict) -> dict:
    """The server's own time by phase over the measured window, and its tokens by kind, from its counters:
      ours   resin:forward_execution_seconds by category (non-overlapping GPU execution intervals): prefill, decode,
             draft, target_verify, idle. A mixed step (prompts read and replies decoded together) is counted under
             prefill, so decode rows that ran in mixed steps sit inside the prefill seconds: stated with the term.
             Tokens: resin:realtime_tokens by mode (prefill_compute includes replay after a retraction; prefill_cache;
             decode), resin:uncached_prompt_tokens_histogram's sum, resin:generation_tokens.
      vLLM   no GPU-time counter by phase. vllm:request_prefill_time_seconds and vllm:request_decode_time_seconds are
             each request's own wall time in the phase, summed: they overlap across concurrent requests (a proxy).
             Tokens: vllm:prompt_tokens_by_source (local_compute, local_cache_hit), vllm:generation_tokens."""
    from arc import agentx_metrics
    try:
        metrics, f = agentx_metrics.export_metrics(art)
    except (OSError, ValueError):
        return {}
    if not metrics:
        return {}
    def by(name: str, label: str) -> dict:
        m = _find(metrics, name) or {}
        return {(s_.get("labels") or {}).get(label): (s_.get("stats") or {}).get("total") for s_ in m.get("series") or []}
    def hsum(name: str):
        m = _find(metrics, name) or {}
        v = [(s_.get("stats") or {}).get("sum") for s_ in m.get("series") or []]
        return sum(x for x in v if x is not None) if any(x is not None for x in v) else None
    def total(name: str):
        return agentx_metrics._total(metrics, name)
    out: dict = {}
    fwd = {k: v for k, v in by("forward_execution_seconds", "category").items() if k}
    if any(fwd.values()):
        busy = sum(v or 0 for v in fwd.values() if v)
        out["gpu_time_by_phase"] = {
            "source": f, "metric": "resin:forward_execution_seconds (non-overlapping GPU execution intervals)",
            "seconds": {k: round(v or 0, 2) for k, v in fwd.items()}, "busy_s": round(busy, 2),
            "share": {k: round((v or 0) / busy, 4) for k, v in fwd.items()} if busy else None,
            "caveat": "mixed steps (prompts read and replies decoded in one step) count as prefill: their decode rows sit inside the prefill seconds"}
        rt = {k: v for k, v in by("realtime_tokens", "mode").items() if k}
        out["tokens_by_kind"] = {"source": f, "prefill_compute": rt.get("prefill_compute"), "prefill_cache": rt.get("prefill_cache"),
                                 "decode": rt.get("decode"), "uncached_prompt_completed": hsum("uncached_prompt_tokens_histogram"),
                                 "prompt_completed": total("resin:prompt_tokens"), "generation_completed": total("resin:generation_tokens"),
                                 "what": "realtime_tokens: live committed tokens by mode (prefill_compute includes replay after retraction); "
                                         "*_completed: tokens of completed requests"}
    pre, dec = hsum("vllm:request_prefill_time_seconds"), hsum("vllm:request_decode_time_seconds")
    if pre is not None and dec is not None and (pre + dec):
        out["request_time_by_phase"] = {
            "source": f, "per": "proxy: each request's own wall time in the phase, summed (vllm:request_prefill_time_seconds, "
                                "vllm:request_decode_time_seconds); requests overlap, so these are request-seconds, not GPU seconds",
            "seconds": {"prefill": round(pre, 2), "decode": round(dec, 2)}, "share": {"prefill": round(pre / (pre + dec), 4), "decode": round(dec / (pre + dec), 4)},
            "lacks": "vLLM exports no GPU-execution time by phase"}
        src = {k: v for k, v in by("vllm:prompt_tokens_by_source", "source").items() if k}
        out["tokens_by_kind"] = {"source": f, "prefill_compute": src.get("local_compute"), "prefill_cache": src.get("local_cache_hit"),
                                 "prompt_completed": total("vllm:prompt_tokens"), "generation_completed": total("vllm:generation_tokens"),
                                 "what": "vllm:prompt_tokens_by_source (local_compute, local_cache_hit), vllm:prompt_tokens, vllm:generation_tokens"}
    return out


PROXY = (("server_queue_ms", "vllm:request_queue_time_seconds"), ("server_prompt_ms", "vllm:request_prefill_time_seconds"),
         ("server_decode_ms", "vllm:request_decode_time_seconds"), ("server_ttft_ms", "vllm:time_to_first_token_seconds"))
PROXY_LABEL = "proxy: vLLM server histograms (distribution across requests, not per request)"
PROXY_METHOD = ("aiperf scrapes the server's /metrics ~3 times a second during the measured window and keeps each "
                "histogram's count, sum and cumulative buckets for the window and for every 1-second slice "
                "(server_metrics_export.json). mean = sum / count (exact). p50/p90_bucket: the bucket bounds that hold "
                "the quantile (vLLM's buckets are coarse, e.g. 0-300 ms for queue time: nothing finer can be read from "
                "them). per_10_min: count and mean from the slices. No value is tied to a known request. Not used: the "
                "exact values of requests that ended alone in their 1-second slice, a sample biased toward quiet seconds "
                "(on vLLM DeepSeek c16, 2026-12-01: its TTFT p90 686 ms against the window's 1,000-2,500 ms bucket)")


def _bucket_bounds(buckets: dict, q: float) -> list | None:
    """The (lower, upper] bounds of the cumulative bucket that holds the q-quantile."""
    edges = sorted(((float("inf") if k in ("+Inf", "inf") else float(k)), float(v)) for k, v in buckets.items())
    if not edges or edges[-1][1] <= 0:
        return None
    want, lo = q * edges[-1][1], 0.0
    for edge, count in edges:
        if count >= want:
            return [lo, edge]
        lo = edge
    return None


def histogram_proxy(art: Path, name: str) -> dict | None:
    """A histogram's distribution over the window and per 10 minutes, labelled as a proxy (PROXY_LABEL, PROXY_METHOD);
    None when the server's export does not have it."""
    from arc import agentx_metrics
    try:
        metrics, f = agentx_metrics.export_metrics(art)
    except (OSError, ValueError):
        return None
    m = (metrics or {}).get(name)
    if not m or m.get("type") != "histogram":
        return None
    buckets: dict = {}
    count = total = 0.0
    slices: dict[int, list[float]] = {}
    t0 = None
    for series in m.get("series") or []:
        st_ = series.get("stats") or {}
        count += float(st_.get("count") or 0)
        total += float(st_.get("sum") or 0)
        for k, v in (series.get("buckets") or {}).items():
            buckets[k] = buckets.get(k, 0.0) + float(v)
        for sl in series.get("timeslices") or []:
            t0 = sl["start_ns"] if t0 is None else min(t0, sl["start_ns"])
    for series in m.get("series") or []:
        for sl in series.get("timeslices") or []:
            c, sm = float(sl.get("count") or 0), float(sl.get("sum") or 0)
            acc = slices.setdefault(int((sl["start_ns"] - t0) // 600e9), [0.0, 0.0])
            acc[0] += c
            acc[1] += sm
    if not count:
        return None
    ms = lambda x: None if x is None else round(x * 1e3, 2)  # noqa: E731
    bounds = lambda q: [ms(x) if x != float("inf") else "inf" for x in (_bucket_bounds(buckets, q) or [])]  # noqa: E731
    return {"source": str(f), "metric": name, "per": PROXY_LABEL, "method": PROXY_METHOD, "requests": int(count),
            "mean": ms(total / count), "p50_bucket_ms": bounds(0.5), "p90_bucket_ms": bounds(0.9),
            "per_10_min": [{"from_min": 10 * i, "requests": int(c), "mean": ms(s / c) if c else None}
                           for i, (c, s) in sorted(slices.items())]}


def _steps(files: list[Path]) -> dict:
    """The runner's own step records: decode step time by shape (rows, context held), the share of steps of each phase,
    and the GPU's busy share (sum of step GPU spans over the steps' wall span), per rank and pooled."""
    by: dict[tuple, list[tuple[float, float | None]]] = {}
    phase_ms: dict[str, float] = {}
    busy = gap = 0.0
    t_first = t_last = None
    n = 0
    for f in files:
        for x in _lines(f):
            n += 1
            ph = x.get("phase")
            phase_ms[ph] = phase_ms.get(ph, 0.0) + float(x.get("host_ms") or 0)
            if x.get("gpu_ms") is not None:
                busy += float(x["gpu_ms"])
                gap += float(x.get("gap_ms") or 0)
            t = x.get("t_ns")
            if t:
                t_first = t if t_first is None else min(t_first, t)
                t_last = t if t_last is None else max(t_last, t)
            if ph == "DECODE" and x.get("ctx"):
                ctx = sorted(x["ctx"])
                key = (_bucket(len(ctx)), _bucket(ctx[len(ctx) // 2], DEPTHS + (10**9,)))
                by.setdefault(key, []).append((float(x.get("host_ms") or 0), x.get("gpu_ms")))
    total = sum(phase_ms.values())
    out = {"step_phases": {"source": [str(f) for f in files], "steps": n,
                           "host_share": {k: round(v / total, 4) for k, v in phase_ms.items()} if total else None},
           "decode_step_ms_by_shape": {"source": [str(f) for f in files], "by": {
               f"rows<={k[0]}/ctx<={k[1]}": {"steps": len(v), "host_p50": round(_pct([a for a, _ in v], .5), 3),
                                             "gpu_p50": round(_pct([b for _, b in v if b is not None], .5), 3)
                                             if any(b is not None for _, b in v) else None}
               for k, v in sorted(by.items())}}}
    if busy and gap:
        out["gpu_busy_share"] = {"source": [str(f) for f in files], "value": round(busy / (busy + gap), 4),
                                 "what": "step GPU spans over spans plus the gaps between steps, all ranks pooled"}
    return out


def gaps(ours: dict, ref: dict) -> list[dict]:
    """Ours minus the reference, in ms per output token, largest first. Positive: we spend more. The rows add up to the
    whole difference in time per output token (reply time plus the first token spread over the reply)."""
    rows = [("steady decode step (per token)", "steady_ms_per_token"),
            ("stopped behind another request's prompt (per token)", "stalled_behind_a_prompt_ms_per_token"),
            ("stopped otherwise (per token)", "stalled_otherwise_ms_per_token"),
            ("first token, spread over the output tokens", "ttft_ms_per_output_token")]
    out = []
    for name, k in rows:
        a, b = ours.get(k), ref.get(k)
        if a is None or b is None:
            continue
        out.append({"gap": name, "ours_ms": a, "ref_ms": b, "diff_ms": round(a - b, 3)})
    return sorted(out, key=lambda r: -r["diff_ms"])


# ---- the v3 overhead loop's weights (arc/overhead_loop.py: scenario_weights) ----------------------------------------
def _regime(rs: list[dict], tl: Timeline, t: float) -> tuple[tuple, int, int] | None:
    """The regime at time t: (bucketed key, users, tokens), or None when nothing is in flight (traffic_shares)."""
    dec, pre = tl.at(t)
    if not dec and not pre:
        return None
    if dec and not pre:
        held = sorted(int(rs[i]["isl"] + rs[i]["osl"] * min(1.0, (t - rs[i]["first"]) / max(1e-9, rs[i]["end"] - rs[i]["first"])))
                      for i in dec)
        kind, users, tokens = "decode", len(dec), held[len(held) // 2]
    elif pre and not dec:
        kind, users = "prefill", len(pre)
        tokens = max(int(rs[i]["isl"] * min(1.0, (t - rs[i]["start"]) / max(1e-9, rs[i]["first"] - rs[i]["start"])))
                     for i in pre)
    else:
        kind, users, tokens = "mixed", len(dec), max(rs[i]["isl"] for i in pre)
    return (kind, _bucket(users), _bucket(tokens, DEPTHS + (10**9,))), users, tokens


def traffic_shares(art: Path) -> dict:
    """Each regime's share of the load's busy time, client side: at every SAMPLE_S, decode (only replies), prefill (only
    prompts being read) or mixed (both); users = the streams decoding (prefill: the prompts being read); tokens = the
    median context the decoding requests hold (decode: prompt plus the reply so far, as a linear estimate), the depth
    reached in the prompt (prefill: a linear estimate over its read time), or the prompt's length (mixed). Keys are
    bucketed by users (BATCHES) and, for decode, context (DEPTHS); each key's own median users and tokens name it.
    Evidence per key: its samples and seconds, and the chunks the client received in it with their mean gap (one chunk
    per decoding stream per engine step: the step time as the client sees it; steps = chunks / users). Idle (nothing in
    flight) is left out and reported as idle_share."""
    rs = records(art)
    tl = Timeline(rs)
    t0, t1 = min(r["start"] for r in rs), max(r["end"] for r in rs)
    cells: dict[tuple, list[tuple[int, int]]] = {}
    gaps_in: dict[tuple, list[float]] = {}
    idle = busy = 0
    for n in range(int((t1 - t0) / SAMPLE_S) + 1):
        got = _regime(rs, tl, t0 + n * SAMPLE_S)
        if got is None:
            idle += 1
            continue
        busy += 1
        cells.setdefault(got[0], []).append(got[1:])
    for r in rs:  # each chunk's gap, under the regime at its middle
        for t, x in _chunks(r):
            got = _regime(rs, tl, t - x / 2e3)
            if got is not None:
                acc = gaps_in.setdefault(got[0], [0, 0.0])
                acc[0] += 1
                acc[1] += x
    shares, evidence = {}, {}
    for key, pts in sorted(cells.items()):
        u = int(st.median(p[0] for p in pts))
        k = int(st.median(p[1] for p in pts))
        name = f"{key[0]}/{u}/{k}"
        shares[name] = shares.get(name, 0.0) + len(pts) / busy
        c, total = gaps_in.get(key, [0, 0.0])
        evidence[name] = {"samples": len(pts), "seconds": round(len(pts) * SAMPLE_S, 1), "bucket": list(key),
                          "chunks": c, "steps": round(c / max(1, u)) if key[0] != "prefill" else None,
                          "mean_step_ms": round(total / c, 2) if c else None}
    return {"shares": {k: round(v, 5) for k, v in shares.items()}, "idle_share": round(idle / max(1, idle + busy), 4),
            "evidence": evidence, "basis": "client side, chunk gaps by batch in flight",
            "sample_s": SAMPLE_S}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ours", type=Path)
    ap.add_argument("ours_gpus", type=int)
    ap.add_argument("ref", type=Path)
    ap.add_argument("ref_gpus", type=int)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    ours, ref = account(a.ours, a.ours_gpus, "ours"), account(a.ref, a.ref_gpus, "vllm")
    unmeasured = {side: sorted(k for k, t in (d.get("measured") or {}).items() if "not_measured" in t)
                  for side, d in (("ours", ours), ("vllm", ref))}
    rep = {"ours": ours, "ref": ref, "gaps_ms_per_output_token": gaps(ours, ref),
           "not_measured": unmeasured,
           "rule": "a term not measured on a side is listed here and may not be given a cause in any report"}
    text = json.dumps(rep, indent=1, default=str)
    if a.out:
        a.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
