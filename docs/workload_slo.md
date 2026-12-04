# The user's workload and SLO drive the run (lane G6)

Today the user's workload and SLO pick the plan and nothing else. AgentX is one fixed corpus. An uploaded trace is not
checked, and a timestamped trace is replayed in a mode nobody chose. The SLO holds only p90 TTFT and p90 tok/s per
user. The gate compares a candidate with the baseline and never with the SLO, and `Goal.target` is only printed.
Lane L2 (`docs/live_loop.md`) makes the planner read traces and turns live capture into the same trace format. This
lane does not touch the planner or capture.

## What aiperf does with a trace today (checked in the harness source, tag agentx-v1.0.14)
- A mooncake trace whose **first row has a `timestamp`** is switched to fixed-schedule replay automatically
  (`aiperf/config/flags/_converter_profiling.py`, `_maybe_auto_promote_trace`; timestamps are shifted to start at 0).
- Our command also passes `--concurrency N`. In fixed-schedule mode that is a cap on sessions in flight
  (`aiperf/credit/issuer.py`). It holds back arrivals once N sessions are open, so a burst is spread out. Our command
  also passes `--benchmark-duration`, which cuts the trace off. And every `conc` point replays the same schedule
  again.
- A trace without timestamps runs as a closed loop at N sessions, with each row's `delay` as think time.

So the user's timestamps are honoured only until the cap or the duration cuts in, and nobody chose that.

## Changes (one commit each, each with a test that fails before it)
1. **Trace schema check** (`arc/trace_schema.py`, called from `spec.Workload`). Every row is checked before the run starts,
   and an error names its line: valid JSON object; exactly one of `input_length`, `text_input`, `messages` or
   `payload`; whole-number lengths of at least 1; `output_length` required (the replay sends `ignore_eos`, so
   without it the engine generates until its context is full); `hash_ids` only with `input_length`, and no more
   than ceil(input_length / 512) of them (the limit of aiperf's prompt builder); `timestamp` and `delay` finite and
   at least 0; timestamps never decreasing within a session; and if any row has a timestamp, every session's first
   row needs one (aiperf fails otherwise). The run keeps the trace's statistics (`workload.trace_stats`: rows,
   sessions, span, mean rate, peak rate per second, token totals, longest request).
2. **Arrival mode** `workload.arrival`, one of:
   - `concurrency` (the default, as today): closed loop at each `conc`. A trace is replayed with
     `--no-fixed-schedule`, so its timestamps no longer switch the mode without anyone choosing it.
   - `timestamps`: only for a trace, and the trace must carry timestamps. One load point, replayed with
     `--fixed-schedule --fixed-schedule-auto-offset`. The cap and the cut are each a stated choice in the workload,
     both off by default. `max_in_flight` (None: no cap, so every request is sent at its own time; a number: aiperf
     holds arrivals past it, and the arrival check below shows the lag). `duration_s` (None: the whole trace; a
     number: the replay stops there). The load point is labelled `conc = [max_in_flight or 1024]`.
   - `rate`: open loop. Each `rates[i]` (requests/s) is paired with its cap `conc[i]`, which also names the load
     point. The arrival pattern is `poisson`, `constant` or `gamma` (with `burstiness`).
   - **Length distributions**: `kind="fixed"` gets `isl_std` and `osl_std` (0 by default, as today). The new
     `kind="mix"` takes `lengths: [{isl, osl, share, isl_std, osl_std}]` and passes it as aiperf's
     `--sequence-distribution`.
3. **SLO fields**, all optional: `p90_ttft` (s), `p90_itl_ms` (inter-token latency, ms), `p90_intvty` (kept),
   `tput_per_gpu` (minimum tok/s/GPU), and `usd_per_mtok_all` (maximum $ per million input+output tokens, at the GPU's
   list price, the same price the budget uses). The check lives in `arc/slo.py` as one function used by the gate,
   the stop rule and the report.
4. **Gate**: `judge()` checks the SLO at every load point. A candidate is **rejected** if it breaks the SLO at a
   load point where the baseline met it, however much faster it is. The verdict names the point and the metric,
   e.g. `breaks the SLO at c8: p90 TTFT 2.41 s > 2.0 s`. A load point that the
   candidate never measured, or that the harness called invalid, counts as a miss. At a point where the baseline also
   misses the SLO, or has no point, the miss is reported and does not reject on its own. A candidate that brings a point inside the SLO, with no throughput
   loss, is confirmed for that reason. Every verdict carries an `slo` block with the result at each point.
5. **Goal.target in the stop rule** (the owner's rule: a target is a checkpoint, never a finish line). With
   `goal.kind="target"`, the round in which the current baseline first meets the target records a `target_met`
   checkpoint, and the loop **continues** until no scope remains, or until the budget or the timeline ends it. The
   target is met at the target's `conc`, or at any measured point when `conc` is unset. The owner setting
   `goal.stop_at_target` (false by default) stops the run at the target instead, for runs limited by cost. The
   report states the target in words, marks its goal column met or missed, and names the round of the checkpoint.

## Verification on GPU (later; needs the lead's go)
`points.point()` checks the arrivals of a timestamp replay. It compares each session's first-request time in the
trace (shifted to start at 0) with that request's `request_start_ns` in `profile_export.jsonl`. It reports the KS
distance between the two arrival CDFs, which is the largest share of requests early or late at any instant, and the
lag at p50, p99 and max (matched by rank), and the peak rate per second of each. A point whose KS distance is over
`workload.arrival_tolerance` (0.01) is not valid. aiperf's own `replay_sched_lag` metrics are a cross-check. CPU tests
cover a faithful replay (passes) and a replay capped at 8 in flight that spreads the bursts (fails, KS 0.03).

The check: replay `arc/tests/fixtures/bursty_trace.jsonl` (10 bursts, 30 s apart, of 40 requests 250 ms apart;
2,000 prompt and 100 reply tokens) on its timestamps against the reference engine, on one GPU (about 10 min):

```
cd /home/gaurav/Work/Compilers/autoresearch-claude-g6
RID=$(/home/gaurav/anaconda3/bin/python -c "from arc import runs; from arc.spec import RunSpec; \
print(runs.create(RunSpec.model_validate({'model': 'openai/gpt-oss-20b', 'hardware': {'gpu': 'H200', 'count': 1}, \
'budget_usd': 10, 'workload': {'kind': 'trace', 'trace_name': 'bursty_trace.jsonl', 'arrival': 'timestamps', \
'trace_jsonl': open('arc/tests/fixtures/bursty_trace.jsonl').read()}})))")
/home/gaurav/anaconda3/bin/python -c "import json,sys; s=json.load(open(f'runs/{sys.argv[1]}/spec.json')); \
json.dump({'spec': s, 'conc': [1024], 'duration_s': 580, 'timeout_s': 2400}, open(f'runs/{sys.argv[1]}/p.json','w'))" $RID
/home/gaurav/anaconda3/bin/python -m infra.launcher.job agentx --run $RID --params runs/$RID/p.json --out runs/$RID/r.json
/home/gaurav/anaconda3/bin/python -c "import json,sys; print(json.load(open(f'runs/{sys.argv[1]}/r.json'))['points'][0]['arrival'])" $RID
```
Pass: `ks < 0.01`, `sent == scheduled == 400`, and `peak_rps_sent` 4 (the bursts kept their shape).

## Not in this lane
Planner workload reading and live capture (L2). Load points stay keyed by concurrency everywhere (about 40 places).
That is why a rate point is named by its cap. Changing the key is a follow-up.
