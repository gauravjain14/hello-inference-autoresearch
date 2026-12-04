# arc API v1: the backend for the product app

**Base URL:** `http://127.0.0.1:8431/v1`

| What | Where |
|---|---|
| Server | `/home/gaurav/anaconda3/bin/python -m arc.launcher` |
| Code | `arc/api_v1.py`; routes mounted by `arc/launcher.py` |
| OpenAPI schema | `GET http://127.0.0.1:8431/openapi.json` |
| Interactive docs | `http://127.0.0.1:8431/docs` |

CORS is open to `http://127.0.0.1:*` and `http://localhost:*`. Clients on other origins go through a proxy.

## Contract

**Source of truth.** Every field is derived from the run's append-only, hash-chained ledger
(`runs/<id>/ledger/*.jsonl`) and its `runs/<id>/spec.json`. The server keeps no other state. A response is always
consistent with the ledger at the moment it is read.

**Stability.**
- Within v1, changes are additive only. Fields may be added; none are renamed, retyped or removed.
- Clients must ignore unknown fields.
- A breaking change becomes `/v2`.
- `api_version` appears in `/health`, `/runs` and run detail.

**Formats.**
- Times are unix seconds (float). Money is USD (float). Durations are in the unit their name says (`_ms`, `_s`,
  `_us`, `minutes`).
- `null` means not measured or not applicable. It never means zero.

**Sample data.** Every dry-run number is SAMPLE data. Such runs have `dry_run: true`, points carry
`sample: true`, and spend has `simulated: true`. Never show them as measurements.

**Errors.**
- `404 {"detail": "no run '<id>'"}`.
- `422` when a spec doesn't validate. FastAPI's `detail` lists each field error, for example a GPU count above the
  hardware's own size (a full NVL72 rack is 72), or an unknown GPU type.
- There is no product GPU cap. The operator's workspace concurrency (`operator_queue_limit`) only queues jobs: a run
  that needs more GPUs at once than the operator runs waits, and `/v1/preview`'s `queue` says so. It is never a
  validation error.
- Feasibility is not an error. A spec that doesn't fit still validates, and the fit check says why it doesn't fit.

**Writes.** Create, stop and resume, and the owner's steering ("Steering" below). A run's `spec.json` never changes
after it is created: accepted plan edits are recorded in the ledger and applied on top of it.

The unversioned routes (`/runs`, `/runs/{id}/arc`, `/feasibility`) serve the internal engineering console, the board's
Plate III. They may change without notice. Use `/v1`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/health` | liveness, API version, the operator's queue limit and leased count |
| GET | `/v1/hardware` | GPU types, with memory, bandwidth, list price, scale-up domain, and whether runs can launch on it |
| POST | `/v1/plan` | the deployment plan: candidate layouts with predicted curves, picks, reasons and calibration |
| POST | `/v1/preview` | the feasibility preview for a spec, without creating anything |
| POST | `/v1/runs` | create and start a run (returns its fit check too) |
| GET | `/v1/runs` | runs, newest first (`?status=`, `?limit=`) |
| GET | `/v1/runs/{id}` | one run in full: phases, loop rounds, Pareto vs the reference, levers, kernels, gates, spend, leases |
| GET | `/v1/runs/{id}/events` | the run's event stream (`?since=`, `?limit=`, `?stream=`), each event with its hash link |
| GET | `/v1/runs/{id}/alerts` | the owner's spend alerts: each cap at 80% (`approaching`) and 100% (`reached`) |
| GET | `/v1/runs/{id}/ledger` | every ledger record with `sha`, `prev` and `ok` per stream (`?stream=`): the audit view |
| GET | `/v1/runs/{id}/report` | the stopping-rule verdict and the final report (markdown + structured) |
| POST | `/v1/runs/{id}/stop` | ask the orchestrator to stop. It stops only its own jobs and agents. |
| POST | `/v1/runs/{id}/resume` | restart the orchestrator. Finished phases are skipped. With `{by}` and the operator token it also resumes a pause. |
| POST | `/v1/runs/{id}/reload` | load the checkout's code at the run's next GPU job (`{why, by?, commit?}`): the orchestrator takes that job's GPU lease, hands it to its successor started from the checkout as it is now, and the successor runs the job under it. Nothing running is cut off and no other job can take the GPUs in between. Recorded as `reload_requested` (an operator act), then `reload_started` and `reload_lease_adopted` (the app's). |
| POST | `/v1/runs/{id}/jobs` | ask the run to measure something with its own job (`{job, params, why, by?, prediction?}`; `job` is `profile`, `params` what differs from the run's own: `layout`, `job`, `only`, `roofline`, ...). Queued as `job_requested_operator` (an operator act) and run by the orchestrator at its next phase or kernel-loop round boundary under its own lease and budget. A `prediction` (`{scenario, metric: "step_ms_p50", predicted, band}`), written before the job, is judged against the measured decode step: `jobs/operator_job_done` with `measured` and `verdict` (held or killed). |
| POST | `/v1/runs/{id}/jobs/{tag}/cancel` | withdraw an operator job the run has not started (`{why, by?}`): recorded as `job_cancelled_operator`; the orchestrator never runs it. |
| POST | `/v1/runs/{id}/priority` | the run's GPU priority, `{"priority": "lane" \| "low", "why": "..."}`. Runs created here start at `lane`. |
| GET | `/v1/leases` | project-wide GPU leases against the operator's queue limit (live lanes have priority) |
| GET | `/v1/runs/{id}/proposals` | what the run proposed (plan, lever rankings, lane staffing, merges), with status, history and edit schema; the pause, the review window, pending requests, the direction given |
| GET | `/v1/runs/{id}/proposals/{pid}` | one proposal |
| POST | `/v1/runs/{id}/proposals/{pid}/edit` | change a proposal (`{edit, by, why}`), validated against its schema |
| POST | `/v1/runs/{id}/proposals/{pid}/approve` | approve it (`{by, why}`): ends its review window |
| POST | `/v1/runs/{id}/proposals/{pid}/veto` | veto it (`{by, why}`) |
| POST | `/v1/runs/{id}/nudge` | free-text direction (`{text, target?, by, why}`) to the run, a lane, an agent, a lever or a proposal |
| POST | `/v1/runs/{id}/redirect` | a nudge plus a forced re-plan |
| POST | `/v1/runs/{id}/pause` | hold the run at its next checkpoint (`{by, why}`) |
| POST | `/v1/runs/{id}/review-window` | how long later proposals wait for the owner (`{window_s, by, why}`) |

### `GET /v1/hardware`
`{operator_queue_limit, cap, in_use, price_source, gpus: [...]}`. Each GPU: `type, mem_gb, hbm_tbs, usd_per_h, cc,
bf16_tflops, fp8_tflops, launchable, domain ("NVLink node" | "NVL72 rack" | "Infinity Fabric node" | "PCIe server"),
domain_size, max_gpus, link_gbs, price_source`. `launchable: false` (GB200/GB300-NVL72, MI300X, MI325X, MI355X): the
planner analyzes it and a spec may name it, but its GPU phases wait for an execution backend. `max_gpus` is the most a
spec may ask for (the hardware's own limit).

### Run spec (request body of `/v1/preview` and `/v1/runs`)
The same model as `arc/spec.py` `RunSpec`. Only `model` is required.
```jsonc
{
  "model": "openai/gpt-oss-20b",              // Hugging Face id (org/name)
  "revision": null,                           // optional commit; default: the repo's head
  "hardware": {"gpu": "H200", "count": 1},    // gpu: one of /v1/hardware types; count 1..its max_gpus (72 on NVL72)
  "budget_usd": 25,                           // Modal spend cap, (0, 800]
  "timeline_h": 4,                            // wall-clock cap, (0, 168]
  "max_rounds": null,                         // optional: no loop round starts after this many (stop verdict max_rounds)
  "workload": {
    "kind": "agentx",                         // "agentx" | "fixed" | "mix" | "trace"
    "mode": "official",                       // agentx: "official" (InferenceX defaults, 3600 s; the default) | "fast" (experimental, 1200 s; development only)
    "conc": [8],                              // concurrency points; the reference is measured at each
    "duration_s": null,                       // override the mode's point duration (<900 s is not submission-valid)
    "isl": null, "osl": null,                 // fixed: input / output tokens
    "isl_std": 0, "osl_std": 0,               // fixed: their spread (aiperf's normal sampling)
    "lengths": [],                            // mix: [{"isl", "osl", "share", "isl_std", "osl_std"}], shares sum to 1
    "trace_name": null, "trace_jsonl": null,  // trace: file name + content (mooncake-style JSONL), stored with the run;
                                              // checked row by row (arc/trace_schema.py): a bad row is a 422 naming
                                              // its line; the summary is kept as "trace_stats"
    "arrival": "concurrency",                 // "concurrency": closed loop at each conc point | "rate": open loop at
    "rates": [],                              //   rates[i] req/s with at most conc[i] in flight | "timestamps": a trace
    "pattern": "poisson", "burstiness": null, //   on its own times (one point); rate: "poisson" | "constant" | "gamma"
    "max_in_flight": null,                    // timestamps: cap on sessions in flight (null: none); duration_s cuts it
    "arrival_tolerance": 0.01                 // timestamps: max KS distance of sent vs trace arrivals for a valid point
  },
  "goal": {"kind": "pareto", "factor": 2.0,   // beat the reference by this factor at every interactivity level
           "target": null,                    // or kind "target": {"conc", and any SLO field below}: a checkpoint
           "stop_at_target": false},          // true: stop the run when the target is met (else it continues)
  "reference": "vllm",                        // "vllm" | "sglang" (sglang: not implemented in the jobs yet)
  "fidelity": {"metric": "kl_k3", "threshold": 1e-5, "accuracy_eval": "gsm8k",
               "accuracy_n": null,            // GSM8K questions; null: the smallest safe size for accuracy_tol (docs/evals.md)
               "accuracy_tol": 0.005,         // a candidate's score may be at most this far below the reference's (docs/fidelity_gate.md)
               "accuracy_accept_small": false,  // keep an accuracy_n below the safe size (the plan states its wrong-fail rate)
               "eval_alpha": 0.05,            // the evals' sign test; a harmless change passes it >= 1 - alpha of the time
               "evals": []},                  // more evals: {name, kind: jsonl|needle|tool_call, jsonl, tol, accept_small}
  "lanes": {"kernels": true, "step": true, "sched": true, "runtime": true, "specdec": true, "arith": true,
            "max_agent_usd": 25.0, "max_api_usd": null, "max_job_usd": 20.0, "max_iterations": 2, "max_concurrent": 3,
            "agents": "auto", "agent_model": null},
  "dry_run": false,                           // true: every phase and the loop with mocks, no GPU, no spend
  "note": null,
  "slo": {"p90_intvty": null, "p90_ttft": null,  // the user's service level, each limit optional; the planner's
          "p90_itl_ms": null,                 // default for the two it plans with (30 tok/s, 3 s); the gate rejects a
          "tput_per_gpu": null,               // candidate that breaks a limit at a load point where the baseline met
          "usd_per_mtok_all": null},          // it (input + output tokens at the GPU's list price)
  "deployment": null,                         // the accepted /v1/plan candidate: {candidate, label, gpus, engine,
                                              // pd_ratio, af_ratio, pools, plan_version, sample}; stored as given
  "live": {"enabled": false,                  // live optimization (docs/live_loop.md); off unless the user turns it on
           "deployed_run": null, "source": null,  // a live run: the run whose engine is served, and its telemetry folder
           "window_s": 900, "false_trigger_days": 30, "hysteresis": 2, "shape_shift": 1.5, "slo_percentile": 90,
           "capture_prompts": false, "auto_deploy": false, "canary_max_share": 0.5,
           "rerun_budget_usd": null},         // null: a re-run gets the parent run's budget
  "origin": null                              // a re-run: {parent, parent_commit, live_run, proposal, profile, alert}
}
```
A trace workload is planned from the trace itself (mean prompt and output tokens, the think time of later turns, the
share of prompt tokens its `hash_ids` reuse; `arc.planner.workload.from_trace`). A trace the planner can't read is
planned with AgentX's shapes, and the plan's assumptions say so.
`slo` and `deployment` are stored in `spec.json`. Phase 0 (`plan`) plans for `deployment.gpus` (else
`hardware.count`), records the accepted candidate as the choice (`chosen_by: "user"`), and otherwise records the
planner's pick for the SLO. The full plan is the run's `artifacts/plan.json`.

### `POST /v1/preview`
This is the form's live fit check, with no side effects. Run it as the user types, debounced; it takes about a
second because it reads the model's config from Hugging Face.
```jsonc
{
  "spec": { /* the validated, normalized spec */ },
  "would_refuse": false,
  "usd_per_h": 4.99, "budget_hours": 5.01,
  "phases": [{"name": "plan", "title": "Deployment plan: ..."}, {"name": "feasibility", ...}, ...],  // the 11 phases
  "stop_rule": "Stop only when every phase in every measured load regime is at its floor and every lever is measured and closed; ...",
  "feasibility": {
    "fits": true,
    "verdict": "Fits: 13.8 GB weights per GPU, 102 GB left for KV (~4.14M tokens, 31 sequences at 131k context). $4.99/h, so the budget buys ~5.0 GPU-hours.",
    "model": "openai/gpt-oss-20b", "revision": "6cee5e81...", "model_type": "gpt_oss",
    "weights_gb": 13.76, "host_gb": 0.0, "per_gpu_weights_gb": 13.76, "overhead_gb": 11.3, "gpu_mem_gb": 141,
    "kv_gb_per_gpu": 101.9, "kv_bytes_per_token": 24576, "kv_method": "12 full-attention layers x 2 x 8 KV heads x 64 x 2 B; ...",
    "kv_approximate": false, "max_context": 131072, "workload_context": 131072,
    "max_tokens_kv": 4144640, "seqs_at_context": 31, "usd_per_h": 4.99, "budget_hours": 5.0,
    "notes": ["Model context 131,072 is below AgentX peaks: the harness keeps only traces that fit (--max-context-length 131072), as InferenceX does."],
    "gated": null, "error": null
  }
}
```
Examples of refusals, quoted verbatim:
- "Doesn't fit: 308 GB of weights per GPU plus ~6 GB overhead exceeds 90% of 80 GB on 1x H100. It needs at least 6x
  H100. The deployment planner (POST /v1/plan) shows the layouts that fit."

The preview also returns `queue: {queues, reasons, operator_queue_limit}`: whether the run's GPU phases will wait, and
why (more GPUs than the operator runs at once; or a GPU type with no execution backend here, such as GB300-NVL72 or
AMD parts, which can be planned and specified but not launched yet).

### `POST /v1/plan`
The deployment plan, computed from first principles on the CPU in a few seconds (`arc/planner`, phase 0 of every run).
Request:
```jsonc
{"model": "deepseek-ai/DeepSeek-V4.1-Flash", "revision": null,
 "hardware": {"gpu": "GB300-NVL72", "count": null},          // null: the planner chooses, up to the hardware's max_gpus
 "workload": {"kind": "agentx", "mode": "fast", "conc": [8]},  // as in the run spec
 "slo": {"p90_intvty": 50, "p90_ttft": 2.0}}                   // either may be null: the default applies (assumptions say so)
```
Response (the shape lane U proposed in `docs/app_api_requests.md`, adopted as is; fields marked + are additions):
```jsonc
{"plan_version": "1", "mock": false,
 "model": {"id", "family", "weights_gb", "moe": {"experts", "per_token", "shared+"}, "kv_bytes_per_token",
           "attention+", "active_params_b+", "host_tables_gb+", "precision+", "drafter+"},
 "hardware": {"gpu", "domain", "domain_size", "mem_gb", "hbm_tbs", "usd_per_h",
              "max_gpus+", "tflops+", "link_gbs+", "scaleout_gbs+", "host_gb+", "host_link_gbs+", "price_source+"},
 "workload": {"label", "isl", "osl", "prefix_hit+", "think_s+"},
 "slo": {"p90_intvty", "p90_ttft"},                   // the values applied (defaults filled in)
 "candidates": [{
   "id": "16x-gb300-nvl72-pd-8p-dp-attn2-ep2-x4-8d-dp-attn8-ep8-dynamo-sglang",
   "label": "PD 8P[DP-attn2+EP2 x4] : 8D[DP-attn8+EP8]", "engine+": "dynamo-sglang", "gpus": 16,
   "pd_ratio": [8, 8], "af_ratio": null,
   "pools": [{"role": "prefill", "gpus": 8, "engines+": 4, "gpus_per_engine+": 2, "tp": 1, "pp": 1, "ep": 2,
              "dp_attention": 2, "cp": 1}, ...],   // role: serve | prefill | decode | attention | ffn
   "kv": {"tiers": [{"tier": "hbm", "gb": 1290.9, "tokens": 1.2e9}, {"tier": "host", ...}],
          "sessions_at_context": 8400, "context_tokens+": 150000},
   "memory_per_gpu": {"weights_gb", "kv_gb", "working_gb", "total_gb"}, "host_tables+": false,
   "curve": [{"conc", "p90_intvty", "tput_per_gpu", "p90_ttft", "usd_per_mtok",
              "usd_per_mtok_all+", "tpot_ms+", "prefill_busy+", "healthy+", "note+"}, ...],   // predicted, across load
   "at_slo": {...point} | null, "meets_slo": true,
   "binding": [{"phase": "decode", "resource": "HBM bandwidth (weights)", "share": 0.61, "detail": "..."},
               {"phase": "communication", ...}, {"phase": "prefill", ...}],
   "why": "one paragraph", "tradeoffs": ["..."],
   "extrapolated": null | "why the prediction lies outside the calibration data"}],
 "picks": {"latency": "<id>", "throughput": "<id>", "cost": "<id>", "slo": "<id> | null"},
 "pick_points+": {"latency": {"conc", "intvty_p90", "tput_per_gpu", "ttft_p90_s", "usd_per_mtok_out"}, ...},
                                  // each pick's own operating point (the latency pick's is its most interactive)
 "searched+": 1286, "notes+": ["..."],
 "knowledge+": [{"id", "claim", "kind", "confidence", "date", "measured_by", "source", "condition", "effect",
                 "evidence"}],   // the knowledge base's findings for this model family and hardware (docs/kb.md)
 "calibration": {"source", "rows": [{"label", "source+", "conc", "healthy+",
                                     "measured": {"p90_intvty", "tput_per_gpu", "p90_ttft+", "tpot_ms+"},
                                     "predicted": {...same}, "err_tput_pct", "err_intvty_pct",
                                     "err_ttft_pct+", "err_tpot_pct+"}],
                 "mape_tput_pct", "mape_intvty_pct", "mape_ttft_pct+", "median_tput_pct+", "median_intvty_pct+",
                 "points+", "collapsed+", "note+"} | null,
 "assumptions": ["..."]}
```
- `candidates` are sorted best first for the SLO; candidates that only repeat another's per-GPU result with more
  replicas are dropped (unless a pick). `picks.slo` is null when nothing meets the SLO.
- `tput_per_gpu` counts input and output tokens (InferenceX's convention). `usd_per_mtok` is list price per million
  **output** tokens; `usd_per_mtok_all` per million tokens counting cached input.
- `calibration.rows` lists every published point on this hardware, including collapsed ones (`healthy: false`: the
  published run lost its prefix cache or queued without bound). The model doesn't predict collapse, so collapsed rows
  are listed but left out of the mean errors. Show `mape_*` next to the plan: it is the evidence for the numbers.
- An unknown GPU type is a `422`. A count no layout fits returns `candidates: []`, null picks, and a note naming the
  smallest deployment that does fit.
- "meta-llama/Llama-3.1-8B-Instruct is gated on Hugging Face. Fetching it needs your HF token on Modal, which this
  stack never uploads without asking. ..."

### `POST /v1/runs` returns `201`
```jsonc
{"id": "gpt-oss-20b-h200x1-1202-001304", "status": "running", "created": 1796199184.0,
 "feasibility": { /* as in preview */ },
 "links": {"self": "/v1/runs/<id>", "events": "/v1/runs/<id>/events", "report": "/v1/runs/<id>/report",
           "stop": "/v1/runs/<id>/stop", "resume": "/v1/runs/<id>/resume", "board": "http://127.0.0.1:18310/?plate=2&run=<id>"}}
```
- The id is `<model short>-<gpu>x<count>-<MMDD-HHMMSS>`, with `-dry` for dry runs.
- The orchestrator starts detached and survives a launcher restart.
- A spec that doesn't fit is still created. It ends `refused` at its first phase, so the refusal is on the record.
  To check without creating anything, call `/v1/preview`.

### `GET /v1/runs` returns `{api_version, runs: [RunSummary], operator_queue_limit, cap, in_use, now}`
`RunSummary`, which is also the top level of run detail:
```jsonc
{
  "id": "...", "model": "openai/gpt-oss-20b", "hardware": {"gpu": "H200", "count": 1},
  "budget_usd": 20.0, "timeline_h": 5.0, "dry_run": false, "reference": "vllm", "created": 1796199184.0,
  "workload": {"kind": "agentx", "mode": "fast", "conc": [4], "duration_s": 600, "isl": null, "osl": null},
  "status": "waiting",          // queued | running | waiting (for a GPU lease) | done | failed | refused | stopped | over_budget | timeline
  "phase": "calibration",       // current (or last) phase name
  "phases": [                   // always the 11 phases, in order (plan first)
    {"name": "feasibility", "title": "...", "state": "done", "started": 1796199184.0, "ended": 1796199185.0, "summary": "Fits: ..."},
    // state: pending | running | waiting | done | failed | refused
    // a failed phase also has "cause": its real error line, from the job log, wrappers skipped (e.g. "The checkpoint
    // you are trying to load has model type `inkling2_loop` but Transformers does not recognize this architecture.")
    ...],
  "spend": {"budget_usd": 20.0, "total_usd": 0.42, "billed_usd": 0.0, "estimated_usd": 0.42, "billed_through": null,
            "rule": "billed (modal billing report, apps arc-run-<id>-*) + leased H200-hours after the last billed hour x $4.99/h list price (GPU only)",
            "simulated": false},     // dry runs: simulated: true, billed 0
  "gpus": {"active": 1, "gpu_hours": 0.07,
           "waiting": null},         // while waiting: {"in_use": 5, "cap": 5, "free": 0, "want": 1, "quiet_s": 12,
                                     //   "higher_waiting": [{"label": "lane_a-full-...", "gpus": 4}]}
  "agents": {"running": 0, "done": 0, "api_usd": 0.0},
  "result": {                   // compact result for list rows (per concurrency, ours vs the reference)
    "workload": "agentx", "mode": "fast", "reference_engine": "vllm", "sample": false,
    "points": [{"conc": 4, "ours": {"p90_intvty": 46.1, "tput_per_gpu": 8349.4, "p90_ttft": 1.98, "duration_s": 600},
                "ours_first": {...}, "reference": {"p90_intvty": 213.4, "tput_per_gpu": 26326.7, "p90_ttft": 1.69, "duration_s": 600},
                "intvty_ratio": 0.216, "tput_ratio": 0.317}]},
  "round": 0,                   // latest loop round
  "stop": null,                 // the stopping-rule verdict once reached (see the loop object)
  "headline": "one line for a list row",
  "pid_alive": true,
  "links": {...}
}
```

### `GET /v1/runs/{id}` returns RunSummary plus:
| Field | Shape |
|---|---|
| `spec` | the stored spec |
| `feasibility` | as in preview (null until phase 1 is done) |
| `reference` | `{engine, image, gpus: [names], prompts, accuracy: {eval, n, acc, stderr}}` |
| `engine` | the template engine baseline: `{runner, ready_s, fidelity: {mean_abs_dlogprob, top1_agree, kl_k3_mean, kl_k3_p99, kl_k3_max, tokens, method, pass}, accuracy: {...}, engine_config: {...}}` |
| `pareto` | our points against the reference (below) |
| `accounting` | `{rows: [AccountingRow], summary, round}`: the latest time accounting |
| `signals` | inference-observe's diagnostic pass: `{signals: {kv, prefix_hit_rate, step_mix, ttft, expert_imbalance, spec_acceptance}, advisor_notes: [{detector, title, evidence, change, predicted}]}` or null |
| `loop` | `{rounds: [Round], stop: Stop or null, stop_rule}` |
| `levers` | `[Lever]` with evidence and history |
| `kernels` | `[KernelTask]` (kar) |
| `gates` | `[Gate]`: every gated change and its verdict |
| `agents` | `[Agent]`; `agents_api_usd`: total API spend of the run's lane agents |
| `leases` | `{run: [Lease], project: {cap, in_use, active: [Lease]}}` |
| `decisions` | `[{t, summary}]`: decisions the orchestrator recorded (e.g. the gate's no-regression rule when the template engine itself is above the KL threshold) |
| `ledger` | `{ok, streams: {<stream>: {ok, records}}}`: the hash chain, re-verified on every read |

**`pareto`** has these fields. The x axis is p90 interactivity (tok/s/user); the y axis is throughput per GPU
(tok/s/GPU).
```jsonc
{
  "axes": {"x": "p90_intvty (tok/s/user)", "y": "tput_per_gpu (tok/s/GPU)"},
  "reference": {"engine": "vllm", "points": [Point]},       // the calibration: the reference on the same GPUs, same harness
  "ours": {"latest": [Point],                               // per concurrency, the newest integrated measurement
           "first": [Point],                                // the template engine before any lever (round 0)
           "history": [Point]},                             // every integrated measurement, by round
  "candidates": [Point],                                    // lane gate measurements (tag = gate request id)
  "comparison": [{"conc": 1, "ours": Point, "reference": Point,
                  "intvty_ratio": 5.28, "tput_ratio": 5.278, "ttft_ratio": 0.062}],
  "goal": {"kind": "pareto", "factor": 2.0, "target": null}
}
// Point:
{"conc": 1, "p90_intvty": 1090.8, "tput_per_gpu": 14227.3, "p90_ttft": 0.023, "engine": "resin", "mode": "fast",
 "duration_s": 1200, "requests": 40, "errors": 0, "valid": true, "round": 11, "tag": "integration-r11-c1",
 "t": 1796198378.0, "sample": false}
```
`valid` means the metrics were computed and at most 1% of requests failed, the InferenceX allowance. When it is
false, `invalid_reason` says why. A point with `duration_s` under 900 is a short point, not a submission-grade one.

**AccountingRow** gives the time per phase of a step against its roofline floor, per load regime:
```jsonc
{"regime": "decode b1 @32k", "phase": "weights (GEMM + MoE)", "measured_ms": 0.6249, "floor_ms": 0.6092,
 "gap_ms": 0.0158, "gap_pct": 1.9, "at_floor": true, "lane": "kernels",
 "basis": "2.92 GB weights + 0.81 GB KV per step over 4.8 TB/s x 1"}
```
- Phases: weights (GEMM + MoE), attention, collectives, elementwise + norms, sampling, other kernels, host gap, prefill.
- Each regime also has one row with `"phase": "step"` and `"total": true`.

**Round**, one per loop iteration:
```jsonc
{"n": 1, "started": 1796198299.0, "ended": 1796198305.0,
 "ranked": [{"lever", "lane", "phase", "regime", "gap_ms", "est_gain_pct", "score", "expected_gain_pct", "source", "status"}],
 "staffed": [{"agent": "sched-r1-1", "lane": "sched", "lever": "..."}],
 "verdicts": [{"lever", "lane", "agent", "verdict", "reason", "fidelity", "accuracy", "perf"}],
 "integration": {"branch": "run/<id>/integration", "merged": ["..."], "reverted": null, "verdict": "confirmed",
                 "reason": "...", "commit": "ec0ba29..."},
 "stop": {"verdict": "continue", "open_gaps": 13}}
```
`ranked` is ordered by expected gain. A ranking accounts for the estimated gain, the gap of the targeted phase, the
regime's weight, and inference-observe's signals.

**Stop**, the stopping rule's verdict:
```jsonc
{"verdict": "at_floor",          // at_floor | budget | timeline | stopped | no_open_levers | max_rounds
 "reason": "every phase in every measured regime is at its floor and every lever is closed",
 "open_gaps": [AccountingRow], "open_levers": 0, "round": 12}
```

**Lever**:
```jsonc
{"lever": "anti-thrash admission + host KV tier for agentic sessions [advisor: prefix_cache]",
 "lane": "sched", "phase": "prefill", "regime": null, "est_gain_pct": 25.0,
 "source": "inference-observe advisor (engine)",   // winner-r0 | inference-observe advisor (...) | seed catalog (...)
 "status": "rejected",                              // proposed | staffed | testing | confirmed | merged | rejected | neutral | failed | parked
 "merged": false, "merged_round": null, "merged_commit": null,   // merged: its own gate passed AND an integration gate merged it
 "evidence": "KL k3 3.90e-05 fails 1e-05 (baseline 4.00e-06)",
 "owner": "sched-r1-3", "branch": "run/<id>/sched-r1-3", "commit": "c388960...",
 "gates": ["g-sched-r1-3-1"],
 "history": [{"t": ..., "status": "proposed", "evidence": "..."}, {"t": ..., "status": "staffed", "evidence": "round 1: agent sched-r1-3"}, ...]}
```

**Gate**, one per gated change. Lane gates have `lane` set to the agent's lane. Integration gates have
`lane: "integration"`, `request: "integration-r<n>"`, `merged: [levers]` and `reverted: [levers]`.
```jsonc
{"request": "g-sched-r1-1-1", "agent": "sched-r1-1", "lane": "sched", "lever": "...", "branch": "...", "commit": "c3ff548...",
 "note": null, "state": "judged",                    // queued | running | judged
 "requested": ..., "started": ..., "judged": ...,
 "verdict": "confirmed",                             // confirmed | rejected | neutral | failed
 "reason": "p90 TTFT +457.7% faster (...); KL k3 4.00e-06 < 1e-05; accuracy 0.8041 vs reference 0.8061 (tol 0.02)",
 "fidelity": {"mean_abs_dlogprob", "top1_agree", "kl_k3_mean", "kl_k3_p99", "kl_k3_max", "kl_topk_mean", "tokens", "method", "pass",
              "by_class": {"control" | "prompt" | "continuation": {"n", "kl_k3_mean", "kl_k3_p99", "kl_topk_mean", "top1_agree", "mean_abs_dlogprob"}}},
 "accuracy": {"eval", "n", "acc", "stderr", "pass"},
 "perf": {"metric", "delta_pct", "ttft_gain_pct", "phase", "phase_gain_pct", "ttft_regression"},
 "points": [Point], "step_c1_ms": 3.5753}
```

**KernelTask** is a kar kernel rewrite. The reference is the current op, and best is the best candidate so far. The
floor, and any SOL% derived from it, is **task-declared** (`floor_basis`): it comes from the kernel task's own op
model, written by the lane's agent. Show it as such. The run's own floors and stop decisions come from its time
accounting, never from these.
```jsonc
{"id": "K1", "task": "mxfp4-grouped-gemm-moe-...", "op": "MXFP4 grouped-GEMM MoE at >=85% HBM bandwidth (kar)",
 "status": "candidate", "agent": "kernels-r2-1", "request": "k-kernels-r2-1-1",
 "ref_us": 300.4, "floor_us": 78.5, "best_us": 101.6, "speedup": 2.96, "gate": {"parity": "pass", "perf": "pass"},
 "floor_basis": "task-declared",
 "t": ..., "sample": false}
```

**Agent** is a headless Claude Code lane agent:
```jsonc
{"id": "sched-r1-1", "lane": "sched", "state": "done", "turns": 31, "cost_usd": 0.54, "summary": "...",
 "started": ..., "ended": ..., "lever": "...", "mode": "claude", "round": 1,
 "worktree": "/home/.../autoresearch-claude-runs/<id>/sched-r1-1", "branch": "run/<id>/sched-r1-1", "denials": 1}
// state: running | done | failed | lost (its process ended without a record)
// mode:  claude | mock
```

**Lease**:
```jsonc
{"id": "4676348e7491", "label": "run-<id>-reference", "gpus": 1, "start": ..., "end": ..., "active": false, "lost": false}
```

**The gate** (docs/fidelity_gate.md):
- A candidate's score on every required benchmark may be at most `accuracy_tol` (0.005) below the reference's on the same
  questions.
- KL and top-1 are reported, with an alert (`alerts` in the verdict, a `quality_alert` in the run's alerts) when they
  moved. They reject nothing. `broken` lists NaN, empty or missing answers, which do reject.
- Gate records carry `rule` (`benchmark-v1`; older ones `practical-v1`), `band_info` (the A/B band, information only),
  and `supersedes` when a stored gate was re-judged.
- `fidelity.practical` holds `{short: {rows, tokens, kl_topk_mean, top1_agree}, long: {...}, excluded: [{row, tokens,
  ref_prompt_acc, ours_prompt_acc}]}`.
- The accepted engine's fidelity is a `loop`/`fidelity_accepted` event.

`reference` in run detail also carries `ab_band`:
`{"overall": {...}, "by_class": {class: {...}}, "rows", "method"}`.

### `GET /v1/runs/{id}/events?since=<unix s>&limit=500&stream=phases&stream=loop`
```jsonc
{"events": [{"id": "phases:3", "t": 1796199185.0, "stream": "phases", "kind": "phase_done",
             "summary": "13.79 GB at 6cee5e81 (already cached)", "error": false,
             "sha": "c1a610f5...", "prev": "0000...", "ok": true}, ...],   // ok: this record's hash link verifies
 "more": false, "next_since": 1796199185.0}
```
- Events are every ledger record, oldest first.
- `id` is `<stream>:<record index>`. It is stable because the ledger is append-only.
- `since` is inclusive. Poll with `since=next_since` and drop ids you have already seen.
- Streams:
  - `control`: created, orchestrator start, stop and resume, run outcome
  - `phases`
  - `jobs`: each Modal job, with its app and minutes
  - `points`
  - `accounting`: time accounting and inference-observe signals
  - `levers`
  - `agents`
  - `gate`
  - `kar`
  - `loop`
  - `decisions`

The detail also carries `api: {spent_usd, cap_usd, cap_derived, agent_cap_usd, job_cap_usd}` (the agents'
model-API spend, metered by the proxy, against the run's caps; `cap_derived` when `lanes.max_api_usd` was left empty
and the cap comes from `RunSpec.api_cap()`) and `alerts` (below).

### `GET /v1/runs/{id}/alerts` returns `{alerts: [...]}`
Each alert: `{t, level: "approaching"|"reached", scope, spent_usd, cap_usd, summary}`. Scopes: `agent:<name>:api`
(`lanes.max_agent_usd`), `run:api` (the run's API cap: `lanes.max_api_usd`, or derived by `RunSpec.api_cap()`),
`agent:<name>:jobs` (`lanes.max_job_usd`, GPU jobs: docs/gpu_jobs.md) and `run:budget` (`budget_usd`). A scope where
a request was refused for its cap counts as `reached`. Each level fires once per scope. The model-API proxy meters agents' spend from the API's
own `usage` and refuses requests past either API cap. Alerts are also in the event stream (stream `alerts`).

### `GET /v1/runs/{id}/report`
```jsonc
{"id": "...", "status": "done", "final": true,           // final: the report phase has run
 "verdict": "at_floor", "reason": "...", "stop_rule": "...",
 "open_gaps": [AccountingRow], "pareto": [/* pareto.comparison */], "accounting": [AccountingRow],
 "levers": {"confirmed": 13, "rejected": 5, "neutral": 8}, "spend": { /* as in RunSummary */ },
 "decisions": ["..."], "markdown": "# Run ...\n..."}       // markdown: runs/<id>/report.md (null until written)
```
Until the run ends, the report shows the current state with `final: false`.

### `POST /v1/runs/{id}/reviews/{request}/accept`
An operator asks to accept one blocking finding of a gate's independent review (or `"NC"`: merge without the negative
control). Acceptance is an owner's interactive step: the app's accept form takes the token the owner types (never
stored by the app), sent as header `X-Arc-Operator-Token`; at a terminal, `python -m arc.review accept` prompts for it
and for a confirmation. The token (`python -m arc.review operator-secret`) is never visible to any agent: every
sandbox masks `state/`. `by` must be on the owners list (`state/operator.json` `owners`). The request is signed and queued; only the orchestrator records it,
at its next step (resume a stopped run).
```jsonc
// request
{"finding": "F1", "by": "lead", "reason": "the default is configuration, not a benchmark special case"}
// response
{"ok": true, "sha": "<ledger record>", "pending": true, "orchestrator_alive": false,
 "note": "recorded by the orchestrator at its next step: resume the run"}
```
`403` without the operator token or for a name not on the owners list; `422` for an unknown request or finding, or a
missing reason. In `/v1/runs/{id}`, each `gates[]` entry of a
reviewed gate carries `review` (`findings[]` with `id, severity, rule, file, line, issue, fix`;
`touches_kv_or_graphs`, `kv_graph_hits`, `reviewer`, `summary`), `accepted[]` (signed acceptances the orchestrator
recorded), and for confirmed gates `review_status` (`clear`, `negative_control`: `not needed | passed | failed |
missing | accepted without one | unknown (not reviewed)`, `blocking` ids). A gate with no recorded review is not clear.
A lever whose review blocks the merge has status `review_blocked`.

### `POST /v1/runs/{id}/priority`
Sets the run's GPU priority. The body is `{"priority": "lane" | "low", "why": "..."}`, and anything else gets a 400.
- **`lane`**, the default for every run created through `POST /v1/runs`: the run's GPU jobs post a plain lease
  want labelled `run-<id>-<tag>`. The lanes see it and yield to it, and it is served as a lane's would be. Only an
  open `lane_a-*` want holds it back. Once started, its jobs don't yield to lanes.
- **`low`**: the run waits until the lanes are idle and yields to every lane (`arc/lease_low.py`).

The running orchestrator reads the latest setting at its next lease poll, so no restart is needed. Each call is
recorded (`priority_set` in the `control` stream), and the report lists it under "Operator interventions"; the
launch default is not counted as one.

### `POST /v1/runs/{id}/stop` and `POST /v1/runs/{id}/resume`
- Stop returns `{"ok": true, "orchestrator_alive": true}`.
  - The orchestrator stops at its next check (within about 30 s while it waits for a lease, about 15 s during a job).
  - It stops its own Modal job and agents, and writes the report.
- Resume returns `{"ok": true, "pid": 12345}`, or `{"ok": true, "already_running": true}`.
  - A new orchestrator skips finished phases and continues the loop from the ledger.
  - With a body `{"by": "<owner>", "why": "..."}` and the operator token it also resumes a pause (signed, as every
    steering request; the response carries it as `steer`). Without them a paused run stays paused, and the response
    says so (`paused: true`, `note`).

### `GET /v1/leases`
```jsonc
{"operator_queue_limit": 5, "cap": 5, "in_use": 5, "active": [Lease], "recent": [Lease]}   // recent: last 24 h, all lanes
```
`operator_queue_limit` is this operator's workspace concurrency (state/operator.json `gpu_cap`, read on every check),
shared with the project's live lanes, which keep priority (PLAN.md, GPU scheduling policy). `cap` is the same number,
kept for v1 clients. It never limits what a run may ask for: a job that needs more GPUs at once queues until the
operator raises the limit.
- A job that waits writes a `want` line.
- A launcher run never takes a GPU while a lane's want is open.
- A running launcher job yields to one: the event stream shows `jobs`/`job_yielded`. A run's phase shows `waiting`,
and `gpus.waiting` says why, until a GPU frees.

## Steering

A run proceeds on its own; steering lets the owner change what it does while it runs. Code: `arc/steering.py`
(model, validation, the orchestrator's side) and `arc/api_steering.py` (routes). Tests: `arc/tests/test_steering.py`
and `arc/tests/test_steering_dry.py`.

**Proposals.** At each decision point the orchestrator records a proposal in the `proposals` ledger stream:

| id | type | what | made |
|---|---|---|---|
| `plan-1` (`plan-2`, ... after a redirect) | `plan` | the chosen deployment, the concurrency points and the SLO | the plan phase |
| `levers-r<n>` | `levers` | loop round n's ranking (top 12, predicted gains) and the levers it staffs | each round |
| `lane-<agent>` | `lane` | one lane agent: its lane, lever, model-API budget, brief note | before the agent starts |
| `merge-r<n>` | `merge` | the confirmed, review-clear levers round n merges, with their commits | before the merge |

Status: `proposed` → `accepted` | `edited` | `vetoed`, and `superseded` once a newer proposal of the type replaces it
(a new round's ranking, a re-plan). An `accepted` or `edited` proposal can still be steered while the run can honour
it.

**The review window.** Each proposal waits `window_s` seconds for the owner, then the run accepts it itself
(`decided: {"by": "orchestrator", "auto": true}`). Default 0 (`spec.steering.window_s`): zero-handholding, accepted at once. Approve, edit or veto
ends the wait early. `POST /review-window` changes it for later proposals.

**Writes.** Every steering write needs header `X-Arc-Operator-Token` (the operator token, as for review acceptances)
and `by`, an owner's name (`state/operator.json` `owners`); `why` is optional and shown in the report. A write is
checked and validated, then queued as `steer_requested` in the `control` stream, signed with the operator secret.
The orchestrator verifies it at its next checkpoint (before every phase and GPU job, at each loop round, and every few
seconds while agents work) and records `steer_applied` with `effect` (what it changed) or `steer_refused` with `why`,
signed with its own key, in the `steering` stream: only the orchestrator writes it, and the ledger anchor halts the run
if anything else does. A request that is forged, unsigned, malformed, replayed, for another run or no longer valid is
refused and does nothing. Response of every write:
```jsonc
{"ok": true, "sha": "<control record>", "pending": true, "orchestrator_alive": true,
 "note": "applied by the orchestrator at its next checkpoint"}          // "...: resume the run" when it isn't running
```
Errors: `403` no or wrong token, or `by` not an owner; `404` no such run or proposal; `422` the request doesn't
validate (`detail` says which field and why); `409` valid, but the run can no longer honour it (`detail` says why).

### `GET /v1/runs/{id}/proposals`
```jsonc
{"proposals": [{
   "id": "levers-r2", "type": "levers", "round": 2, "status": "edited",
   "content": { /* by type, below */ }, "options": { /* by type */ }, "rationale": "round 2: 7 open levers ranked ...",
   "window": {"s": 0, "until": 1796260000.1}, "created": 1796259611.0,      // times: unix seconds
   "decided": {"by": "owner", "t": 1796259700.0, "why": "CP first", "auto": null},   // by "orchestrator", auto true:
                                                                                  // accepted by the run itself
   "acted": {"t", "summary"} | null,                  // the run acted on it (an agent started, a merge ran)
   "history": [{"status": "proposed", "t", "by": "orchestrator", "why": null, "effect": "<rationale>"},
               {"status": "edited", "t", "by": "owner", "why": "...", "effect": "<what it changed>", "edit": {...},
                "request": "<control sha>", "auto": null}],
   "edit_schema": { /* JSON Schema of the edit body's `edit` */ }}],
 "paused": false, "pause": {"since", "by", "why", "request"} | null,
 "window_s": 0,
 "pending": [{"sha", "t", "action", "proposal", "edit", "text", "target", "window_s", "by", "why"}],  // not applied yet
 "nudges": [{"id": "N3", "text", "target", "by", "why", "t", "redirect": false,
             "routed_to": ["sched-r2-1"],              // agents running it when it was applied
             "effect": "direction N3 routed to 1 live agent(s) at their next lane-tool call (...), and to ...",
             "seen_by": [{"agent": "sched-r2-1", "t": 1796259800.0}]}],   // proof of delivery: the agent was shown it
 "refused": [{"request", "t", "why"}],
 "orchestrator_alive": true}
```
Content, options and edits by type:
- **plan**: `content {candidate, label, gpus, engine, at_slo, conc, slo: {p90_intvty, p90_ttft}, chosen_by, locked}`;
  `options {candidates: [{id, label, engine, gpus, pd_ratio, af_ratio, pools, at_slo, meets_slo}], picks}`. Edit
  `{candidate?, conc?: [int 1..1024], slo?: {any SLO field}}`. The run re-plans on it (CPU, seconds) and then
  works to it: the concurrency points every measurement uses, the SLO the plan is made for and every later gate is
  held to, the deployment it records. `locked` lists what can no longer change: `conc` once calibration has started (the bar is measured at
  those points), `candidate` once the engine phase has started (gates would compare across layouts); an edit to a
  locked field is a `409`. **Today the engine job does not deploy the plan's layout**: a candidate edit is recorded
  and its effect says "plan recorded; engine layout unchanged in this version" until the engine job reads
  `spec.deployment` (lane P, after the launch). After the engine phase has started, any re-plan (an SLO edit, a
  redirect) keeps the candidate recorded when that phase started, even when the new plan leaves it off its list (it
  then has no prediction, and the effect says so). What the planner would pick now is `plan.suggested`, never the
  deployment; `plan.kept_deployed` and `plan.on_new_list` say which case it is. A run from before that record whose
  plan was edited or recomputed says in `plan.errata` and the report's limits that its layout may not match. A plan is
  never vetoed (`422`): edit it or redirect.
- **levers**: `content {levers: [{id, lever, lane, phase, regime, expected_gain_pct, why, source, status, pinned}],
  order: [ids], veto: [ids], staff: [ids], k}` (`status` is each lever's status now; `why` its evidence, `source` who
  proposed it). Lever ids are `L` + 8 hex characters;
  names are accepted too. Edit `{order?: [ids], veto?: [ids]}`:
  - `order`: these levers rank first, in this order, from the next round on, while they are open.
  - `veto`: the **whole** set of this ranking's levers that are vetoed. A lever newly in it is closed (`vetoed`); an
    agent working on it is told to commit and finish, then stopped after a grace period (5 min); its clone, branch and
    gate verdicts are kept, and it never merges. A vetoed lever left out of the set reopens (`proposed`). Without
    `veto` the vetoes are unchanged.
  - Veto of the proposal vetoes the levers it staffs (`staff`).
  - A lever whose round has started merging it can't be vetoed (`409`) until that round ends: its integration gate
    decides it.
- **lane**: `content {agent, lane, lever, budget_usd, max_iterations, brief_note}`. Edit `{brief_note?, budget_usd?}`:
  a note goes into the agent's brief, or to the running agent as direction; `budget_usd` can lower the budget before
  the agent starts (raising it, or changing it once it runs, is a `422`/`409` in this version). Veto: the agent is
  not started, or stopped gracefully, and its lever is vetoed. The `port` and `winner` lanes are not vetoed (`422`):
  nudge them, or stop the run.
- **merge**: `content {levers: [{id, lever, lane, commit, agent, status, why}]}`. Edit `{veto: [ids]}` (additive):
  those levers are held out of the merge and vetoed. Veto: the round merges nothing. Once merged, a `409`.

### `POST /v1/runs/{id}/nudge` and `/redirect`
```jsonc
{"text": "try a host KV tier before CP", "target": {"lane": "sched"}, "by": "owner", "why": "long sessions"}
```
`target` is one of `{"lane": ...}`, `{"agent": ...}`, `{"lever": "<id or name>"}`, `{"proposal": "<id>"}`, or absent
for the whole run; an unknown lane, agent or proposal is a `422`. Applied, the direction goes:
- to every running agent it targets, printed on stderr of its next lane-tool call (the agent's context) under
  "operator direction"; the lane tool acknowledges it, recorded as `agents`/`nudge_seen` (`seen_by` above);
- into the brief of every later agent it targets (the next winner pass included, for the whole run).

The planner takes structured edits only: a nudge never changes the plan's numbers, and its effect says so. Direction
outranks an agent's brief, never the gates: the fidelity and accuracy gates and the independent review are unchanged,
and reviewers never see direction. A **redirect** is a nudge plus a forced re-plan: the next loop round recomputes the
plan (`plan-<n+1>` supersedes the last), runs a fresh winner pass that sees the direction, then ranks levers.

### `POST /v1/runs/{id}/pause` and resume
Pause `{by, why}`: at its next checkpoint the run holds. Nothing new starts (no phase, round, agent, gate or GPU job);
GPU jobs already running finish and are recorded; agents hold at their next lane-tool call (each call waits up to
100 s, then exits 3 saying the run is paused; the agent then waits with `steering --wait`, up to 9 min a call). Nothing
is lost. Each wait costs an agent a model turn, so a pause of many hours spends some of its model-API budget. Paused time does not count
against an agent's time limit; the run's timeline keeps running, and a stop still stops it. While paused the run's
phase shows `waiting` with "paused by ...". Resume: `POST /v1/runs/{id}/resume` with `{by, why}` and the token (it
also restarts the orchestrator if it isn't running). Without `by` (no body, or `{}`) resume only restarts a stopped
orchestrator, as before; a paused run stays paused.

### `POST /v1/runs/{id}/review-window`
`{"window_s": 600, "by": "owner"}` (0..86400): later proposals wait that long for the owner before the run accepts them.

### In the report
"Operator interventions" lists every steering act in the order the orchestrator answered it: when, who, what
(`edit plan-1`, `pause`, ...), its effect, why, and the records (`control#i` for the request, `steering#j` for the
answer); refused requests with why; then pending ones. A run nobody steered says
"None: no operator action after launch."

### Limits in this version
- The engine job does not deploy the plan's layout yet (see **plan** above); lane P maps `spec.deployment` onto it
  after the launch and sets `LAYOUT_FROM_PLAN`.
- A lane's budget can only be lowered, and only before its agent starts.
- A paused agent spends a model turn per wait (`steering --wait`, up to 9 min), so a pause of many hours costs some of
  its model-API budget.
- If the orchestrator restarts in the middle of a round, that round's proposals are recorded again under the same ids;
  the latest one is the one shown (the ledger keeps both).

## Building the app on it
- **Launch form:**
  1. `GET /v1/hardware` fills the GPU picker.
  2. Debounced `POST /v1/preview` gives the fit check.
  3. `POST /v1/runs` launches.
- **Runs list:** poll `GET /v1/runs` every 5-10 s. It's cheap; spend comes from a billing cache refreshed every
  10 min.
- **Run page:**
  - `GET /v1/runs/{id}` on open (it can be about 150 KB for a long dry run).
  - Then `GET /v1/runs/{id}/events?since=` every few seconds; re-read the detail when a `phases`, `loop`, `gate` or
    `points` event arrives.
  - Show:
    - the Pareto: `pareto.reference.points` against `pareto.ours.latest`, with `first` as "before";
    - `comparison` as the headline ratios;
    - `loop.stop` as the outcome;
    - `accounting.rows` as where the time goes;
    - `levers` with `evidence` and `history`.
- **Dry runs** (`dry_run: true`) are demos: label every number SAMPLE.
