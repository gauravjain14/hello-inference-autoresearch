"""DeepSeek-V4.1-Flash on 4x H200, fixed benchmark at 16 users: ours against vLLM from the records both loads left
(docs/v2_deepseek.md section 12). No GPU. Every number names its file and field.

  python docs/v2_deepseek_c16_accounting.py OURS_AIPERF_DIR VLLM_DIR [--profile KLOOP_JSONL] [--out FILE]

OURS_AIPERF_DIR: our load's aiperf_artifacts (profile_export.jsonl, server_metrics_export.csv).
VLLM_DIR: vLLM's load folder (profile_export.jsonl, server_metrics_export.csv, server.log).
--profile: a kernel-loop ledger (kloop.jsonl) whose last `profile` record holds the traced FP8 projection shapes.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

CHUNK = 4096  # prompt tokens per prefill step, both engines (frozen-1203 chunk; vLLM max_num_batched_tokens)
ALIGN = 128  # our prefix alignment: every cached count in our load is a multiple of 128


def counters(path: Path) -> dict:
    """aiperf's server_metrics_export.csv: counters (total), gauges (avg), histograms (count, sum), by metric and labels."""
    out: dict = {"counter": defaultdict(list), "gauge": defaultdict(list), "histogram": defaultdict(list)}
    hdr = None
    for r in csv.reader(open(path)):
        if r and r[0] == "Endpoint":
            hdr = r
            continue
        if not r or r[0].startswith("#") or hdr is None:
            continue
        d = dict(zip(hdr, r))
        kind = d["Type"]
        if kind in out:
            out[kind][d["Metric"]].append(d)
    return out


def total(c: dict, metric: str, **labels) -> float | None:
    rows = [d for d in c["counter"].get(metric, []) if all(d.get(k) == v for k, v in labels.items())]
    return float(rows[0]["total"]) if rows else None


def hist(c: dict, metric: str, **labels) -> dict | None:
    rows = [d for d in c["histogram"].get(metric, []) if all(d.get(k) == v for k, v in labels.items())]
    return {"count": float(rows[0]["count"]), "sum": float(rows[0]["sum"])} if rows and rows[0]["sum"] else None


def records(art: Path) -> list[dict]:
    rs = []
    for line in open(art / "profile_export.jsonl"):
        r = json.loads(line)
        md, m = r["metadata"], r["metrics"]
        if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"):
            continue
        v = lambda k: (m.get(k) or {}).get("value")  # noqa: E731
        cached = v("usage_prompt_cache_read_tokens")
        rs.append({"conv": md.get("conversation_id"), "start": md["request_start_ns"] / 1e9,
                   "first": md["request_start_ns"] / 1e9 + (v("time_to_first_token") or 0) / 1e3,
                   "end": md["request_end_ns"] / 1e9, "isl": int(v("input_sequence_length") or 0),
                   "cached": None if cached is None else int(cached)})
    return rs


def idle(rs: list[dict]) -> dict:
    """Seconds of the window with no request in flight, and with only prompts in flight (none decoding)."""
    ev = []
    for r in rs:
        ev += [(r["start"], 1, 0), (r["first"], -1, 1), (r["end"], 0, -1)]
    ev.sort()
    rd = dc = 0
    t0, none, prompts = ev[0][0], 0.0, 0.0
    for t, a, b in ev:
        if rd + dc == 0:
            none += t - t0
        elif dc == 0:
            prompts += t - t0
        rd, dc, t0 = rd + a, dc + b, t
    return {"no_request_in_flight_s": round(none, 1), "only_prompts_in_flight_s": round(prompts, 1),
            "window_s": round(ev[-1][0] - ev[0][0], 1)}


def resume_points(rs: list[dict]) -> dict:
    """Where each continuing turn resumed, against its conversation's previous turn: at the previous prompt's aligned
    end (or beyond), at the previous prefill's last full chunk boundary (prev cached + CHUNK * k), or below that
    boundary by more than a chunk. And what a resume at the previous prompt's aligned end would save, in prompt tokens
    and in prefill steps (ceil(tokens / CHUNK) per request)."""
    by = defaultdict(list)
    for r in rs:
        by[r["conv"]].append(r)
    out = {"continuing": 0, "at_prev_prompt_end": 0, "at_last_chunk_boundary": 0, "near_boundary": 0,
           "below_boundary": 0, "first_turns": 0, "first_turn_tokens": 0, "first_turn_steps": 0,
           "tokens_now": 0, "steps_now": 0, "tokens_at_prompt_end": 0, "steps_at_prompt_end": 0,
           "below_tokens_now": 0, "below_steps_now": 0, "below_steps_at_boundary": 0, "below_steps_at_prompt_end": 0,
           "boundary_tokens_short_of_prompt_end": 0}
    steps = lambda u: math.ceil(u / CHUNK) if u > 0 else 0  # noqa: E731
    for xs in by.values():
        xs.sort(key=lambda r: r["start"])
        u0 = xs[0]["isl"] - xs[0]["cached"]
        out["first_turns"] += 1
        out["first_turn_tokens"] += u0
        out["first_turn_steps"] += steps(u0)
        for p, r in zip(xs, xs[1:]):
            out["continuing"] += 1
            u = r["isl"] - r["cached"]
            boundary = p["cached"] + CHUNK * ((p["isl"] - p["cached"]) // CHUNK)
            end = (min(p["isl"], r["isl"] - 1) // ALIGN) * ALIGN
            uf = r["isl"] - end
            if r["cached"] >= end:
                out["at_prev_prompt_end"] += 1
                uf = u
            elif r["cached"] == boundary:
                out["at_last_chunk_boundary"] += 1
                out["boundary_tokens_short_of_prompt_end"] += end - r["cached"]
            elif r["cached"] >= boundary - CHUNK:
                out["near_boundary"] += 1
            else:
                out["below_boundary"] += 1
                out["below_tokens_now"] += u
                out["below_steps_now"] += steps(u)
                out["below_steps_at_boundary"] += steps(r["isl"] - min(boundary, r["isl"] - 1))
                out["below_steps_at_prompt_end"] += steps(uf)
            out["tokens_now"] += u
            out["steps_now"] += steps(u)
            out["tokens_at_prompt_end"] += uf
            out["steps_at_prompt_end"] += steps(uf)
    return out


def dense_bytes(kloop: Path, regime: str = "decode b6 @170k") -> dict:
    """FP8 projection weight bytes per decode step per GPU from the last profile's traced shapes, as our engine runs
    them (every projection whole on each GPU) and as a 4-way split of the projections vLLM splits under TP4 (wq_b,
    wo_a, wo_b; the shared expert's w13 and w2 as its MoE layer's TP split; the fused wq_a/wkv and the rest whole)."""
    prof = [json.loads(ln)["rec"] for ln in open(kloop) if '"kind": "profile"' in ln][-1]
    site = next(s for s in prof["sites"] if s["site"] == "block32_fp8_projection")
    reg = site["regimes"][regime]
    split_n_k = {(32768, 1280), (1024, 4096), (5120, 8192), (4608, 5120), (5120, 2304)}  # wq_b, wo_a, wo_b, w13, w2
    whole = split = 0.0
    for c in reg["shapes"]:
        w = next(t for t in c["tensors"] if t["name"] == "x1")
        n, k = w["shape"][-2], w["shape"][-1]
        b = math.prod(w["shape"]) * c["count"]  # FP8: one byte per weight
        whole += b
        split += b / 4 if (n, k) in split_n_k else b
    return {"regime": regime, "measured_us": reg["us"], "profile": prof["id"], "commit": prof["commit"],
            "bytes_whole_gb": round(whole / 1e9, 3), "bytes_tp4_gb": round(split / 1e9, 3),
            "floor_us": site.get("floor_us")}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ours", type=Path)
    ap.add_argument("vllm", type=Path)
    ap.add_argument("--profile", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    oc, vc = counters(a.ours / "server_metrics_export.csv"), counters(a.vllm / "server_metrics_export.csv")
    ours_r, vllm_r = records(a.ours), records(a.vllm)
    fwd = lambda cat: max(float(d["total"]) for d in oc["counter"]["resin:forward_execution_seconds"]  # noqa: E731
                          if d.get("category") == cat)
    o = {
        "file": str(a.ours / "server_metrics_export.csv"),
        "requests": total(oc, "resin:num_requests"),
        "prompt_tokens": total(oc, "resin:prompt_tokens"),
        "cached_tokens_device": total(oc, "resin:cached_tokens", cache_source="device"),
        "uncached_tokens_computed": total(oc, "resin:realtime_tokens", mode="prefill_compute"),
        "prefill_gpu_s": fwd("prefill"), "decode_gpu_s": fwd("decode"),
        "decode_tokens": total(oc, "resin:realtime_tokens", mode="decode"),
        "generation_tokens": total(oc, "resin:generation_tokens"),
        "verify_rows": total(oc, "resin:spec_verify_rows", rank="0"),
        "accepted_drafts": total(oc, "resin:spec_accepted_tokens", rank="0"),
        "decode_passes": total(oc, "resin:cuda_graph_passes", mode="decode_cuda_graph", rank="0"),
        "prefill_passes": total(oc, "resin:cuda_graph_passes", mode="prefill_cuda_graph", rank="0"),
        "scheduler_idle_s": total(oc, "resin:scheduler_idle_seconds"),
        "evictions": total(oc, "resin:prefix_cache_evictions"),
        "queue_s": hist(oc, "resin:queue_time_seconds", rank="0"),
        "http_queue_s": hist(oc, "resin:http_queue_time_seconds"),
        "ttft_s": hist(oc, "resin:http_time_to_first_token_seconds"),
        "latency_s": hist(oc, "resin:http_request_latency_seconds"),
        "itl_s": hist(oc, "resin:inter_token_latency_seconds", rank="0"),
        "window_s": round(total(oc, "resin:generation_tokens") / float(
            oc["counter"]["resin:generation_tokens"][0]["rate"]), 1),
    }
    o["hit_rate"] = o["cached_tokens_device"] / o["prompt_tokens"]
    o["acceptance_length"] = 1 + o["accepted_drafts"] / o["verify_rows"]
    o["prefill_tok_per_s"] = o["uncached_tokens_computed"] / o["prefill_gpu_s"]
    o["prefill_tok_per_gpu_s"] = o["prefill_tok_per_s"] / 4
    o["prefill_ms_per_pass"] = 1e3 * o["prefill_gpu_s"] / o["prefill_passes"]
    o["decode_ms_per_pass"] = 1e3 * o["decode_gpu_s"] / o["decode_passes"]
    o["rows_per_decode_pass"] = o["verify_rows"] / o["decode_passes"]
    o["host_between_forwards_s"] = o["window_s"] - o["prefill_gpu_s"] - o["decode_gpu_s"] - o["scheduler_idle_s"]
    o["records"] = {"file": str(a.ours / "profile_export.jsonl"), **idle(ours_r), **resume_points(ours_r)}
    v = {
        "file": str(a.vllm / "server_metrics_export.csv"),
        "requests": total(vc, "vllm:request_success"),
        "prompt_tokens": total(vc, "vllm:prompt_tokens"),
        "cached_tokens": total(vc, "vllm:prompt_tokens_cached"),
        "uncached_tokens_computed": total(vc, "vllm:prompt_tokens_by_source", source="local_compute"),
        "generation_tokens": total(vc, "vllm:generation_tokens"),
        "drafts": total(vc, "vllm:spec_decode_num_drafts"),
        "accepted_drafts": total(vc, "vllm:spec_decode_num_accepted_tokens"),
        "preemptions": total(vc, "vllm:num_preemptions"),
        "steps": hist(vc, "vllm:iteration_tokens_total")["count"],
        "queue_s": hist(vc, "vllm:request_queue_time_seconds"),
        "prefill_s": hist(vc, "vllm:request_prefill_time_seconds"),
        "decode_s": hist(vc, "vllm:request_decode_time_seconds"),
        "ttft_s": hist(vc, "vllm:time_to_first_token_seconds"),
        "latency_s": hist(vc, "vllm:e2e_request_latency_seconds"),
        "window_s": round(total(vc, "vllm:generation_tokens") / float(
            vc["counter"]["vllm:generation_tokens"][0]["rate"]), 1),
    }
    v["hit_rate"] = v["cached_tokens"] / v["prompt_tokens"]
    v["acceptance_length"] = 1 + v["accepted_drafts"] / v["drafts"]
    v["prefill_tok_per_s_lower_bound"] = v["uncached_tokens_computed"] / v["prefill_s"]["sum"]
    v["ms_per_step_wall"] = 1e3 * v["window_s"] / v["steps"]
    v["rows_per_step"] = v["drafts"] / v["steps"]
    v["records"] = {"file": str(a.vllm / "profile_export.jsonl"), **idle(vllm_r)}
    res = {"ours": o, "vllm": v}
    if a.profile:
        res["dense_bytes"] = dense_bytes(a.profile)
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
