"""Active-stream census of an AgentX aiperf run (profiling records only): in-flight, decoding and prefilling
requests over time, ISL/OSL, TTFT and ITL percentiles.  python -m infra.h200.active_streams <profile_export.jsonl>
"""
import json, sys, numpy as np
recs, skipped = [], 0
for line in open(sys.argv[1]):
    if not line.strip(): continue
    r = json.loads(line); md = r["metadata"]
    if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"): continue
    m = r["metrics"]
    v = lambda k: (m.get(k) or {}).get("value")
    if v("time_to_first_token") is None:
        skipped += 1; continue
    recs.append((md["request_start_ns"], md["request_end_ns"], v("time_to_first_token"), v("output_sequence_length"),
                 v("input_sequence_length"), v("inter_token_latency"), md.get("agent_depth")))
recs.sort()
t0 = recs[0][0]; t1 = max(r[1] for r in recs)
grid = np.linspace(t0, t1, 4000)
starts = np.array([r[0] for r in recs], dtype=np.float64); ends = np.array([r[1] for r in recs], dtype=np.float64)
ttft_ns = np.array([r[2] * 1e6 for r in recs])
inflight = np.array([((starts <= t) & (ends > t)).sum() for t in grid])
decoding = np.array([((starts + ttft_ns <= t) & (ends > t)).sum() for t in grid])
osl = np.array([r[3] for r in recs], dtype=float); isl = np.array([r[4] for r in recs], dtype=float)
itl = np.array([r[5] if r[5] is not None else np.nan for r in recs], dtype=float)
out = {"requests": len(recs), "skipped_no_ttft": skipped, "duration_s": round((t1 - t0) / 1e9),
       "inflight_mean": round(float(inflight.mean()), 2), "inflight_p90": float(np.percentile(inflight, 90)),
       "decoding_mean": round(float(decoding.mean()), 2), "decoding_p50": float(np.percentile(decoding, 50)),
       "decoding_p90": float(np.percentile(decoding, 90)),
       "prefilling_mean": round(float((inflight - decoding).mean()), 2),
       "isl_p50": float(np.percentile(isl, 50)), "isl_mean": round(float(isl.mean())),
       "osl_p50": float(np.percentile(osl, 50)), "osl_mean": round(float(osl.mean()), 1),
       "ttft_s_p50_p90_p99": [round(float(x), 3) for x in np.percentile(ttft_ns, [50, 90, 99]) / 1e9],
       "itl_ms_p50_p90": [round(float(x), 2) for x in np.nanpercentile(itl, [50, 90])],
       "ttft_share_of_request_time": round(float(ttft_ns.sum() / (ends - starts).sum()), 3)}
print(json.dumps(out, indent=1))
