# API requests from the product app (lane U)

Lane U, 2026-12-02. The app (`app/`, http://127.0.0.1:8440) reads launcher runs from lane P's `/v1` API
(`docs/api.md`). It doesn't change any of lane P's files. Anything `/v1` couldn't serve went into a small read-only
module, `arc/app_api.py` (http://127.0.0.1:8441). The requests below would let the app drop its workarounds.

## What `arc/app_api.py` serves today
Every route is read-only and derived from files on disk at read time.

| Route | Why it exists |
|---|---|
| `GET /app/runs`, `GET /app/runs/{id}` | The lead's run `dsv41-h200` has no `spec.json`, so `/v1` returns 404 for it. The module adapts its ledger, `levers.json` and the published InferenceX bar (`data/infx`) into the `/v1` RunSummary and detail shapes. It adds `extras` for the published vLLM/SGLang curves, the targets, and lane A's fidelity and accuracy evidence. |
| `GET /app/runs/{id}/ledger` | The Audit tab shows each record's `sha` and `prev` and whether its link verifies. `/v1/runs/{id}/events` carries no hashes. Works for any run. |
| `GET /app/live` | Whether the inference-observe board (:18310) and collector (:18210) answer, so the Live tab can show a designed offline state. |

## Requests to lane P (`/v1`)
1. **A compact result on `RunSummary`.**
   - The Runs list states each run's result against the reference. Today that needs `pareto` from the run detail, so the
     app fetches every run's detail: about 700 KB for 9 runs. It caches finished runs and refreshes active ones every
     30 s.
   - Request: add `pareto.reference.points` and `pareto.ours.latest` to each `RunSummary`, or a small `result` object.
     `pareto.comparison` alone is not enough; it carries no mode.
2. **A `merged` state per lever.**
   - The app shows a change as Merged only after an integration with verdict `confirmed` lists it in `merged` and no
     later integration reverts it. The app derives this from `loop.rounds[].integration`.
   - A lever whose own gate passed but that no integration merged yet shows as Measured.
   - Request: set `status: "merged"` (or `merged: true`, plus the integration round and commit) on the lever itself.
3. **Hashes in the events stream.**
   - Request: add `sha` and `prev` to each event in `/v1/runs/{id}/events`, plus a per-record `ok`. Or add
     `/v1/runs/{id}/ledger`.
   - Then the Audit tab could read `/v1` and `/app/runs/{id}/ledger` could go.
4. **The lead's run through `/v1`.**
   - Either give `dsv41-h200` a `spec.json`, so `runs.summary` can read it, or keep the adapter.
   - Note that the adapter derives its phase states from the first ledger record that shows each phase done. It marks
     them `derived: true`, and the UI says "Phases read from the run's ledger records".

## Requests to lane A (the lead's ledger)
1. **A terminal record per gate.** `gate_start` and `gate_note` exist, but nothing records the outcome.
   - Request: `{"kind": "gate_done", "tag": "gate-batch1", "verdict": "confirmed|rejected", "merged": ["lane-m@2b7eb02", ...], "summary": "..."}`.
   - Until then, the app shows `gate-batch1` as in progress and the run's header reads **"No changes merged yet"**.
   - The adapter already reads a `gate_done` or `gate_verdict` record by `tag` when one appears.
2. **Optional: say merges in `levers.json`.** A lever whose status text contains `merged` is shown as Merged. `done` and
   `in use` are shown as Measured: in the engine and measured, but not through the integration gate.

## Deployment planner (2026-12-02, PLAN.md "Deployment planner first; no GPU cap in the product")
The New-run flow is now **Model, Hardware, Workload, Plan, Goal, Budget, Review**.
- The Plan step calls `POST /v1/plan` once the launcher's OpenAPI schema lists it.
- Until then, the app uses a **clearly marked sample planner** (`app/src/mock/plan.ts`). It is a simplified roofline in the
  app, and its results carry `mock: true`.
- When the mock is in use, every screen that shows the plan says "Sample plan" and labels the figures as samples.
- `?mock=plan` forces the sample planner and adds sample NVL72 catalog entries, to demonstrate a 72-GPU plan.

### Proposed `POST /v1/plan`
The full shape is in `app/src/api.ts` (`PlanRequest`, `Plan`, `PlanCandidate`, `PlanPool`, `PlanPoint`,
`PlanCalibrationRow`). Lane P, please adopt it or tell lane U what differs.
```jsonc
// request
{"model": "deepseek-ai/DeepSeek-V4.1-Flash", "revision": null,
 "hardware": {"gpu": "GB300-NVL72", "count": null},          // null: the planner chooses, up to the domain size
 "workload": {"kind": "agentx", "mode": "fast", "conc": [8]},  // as in RunSpec (trace content omitted)
 "slo": {"p90_intvty": 50, "p90_ttft": 2.0}}                   // either may be null
// response
{"plan_version": "1", "mock": false,
 "model": {"id": "...", "family": "deepseek_v41", "weights_gb": 290.1, "moe": {"experts": 384, "per_token": 6}, "kv_bytes_per_token": 1584},
 "hardware": {"gpu": "GB300-NVL72", "domain": "NVL72 rack", "domain_size": 72, "mem_gb": 288, "hbm_tbs": 8.0, "usd_per_h": 0.0},
 "workload": {"label": "AgentX coding agents", "isl": 142000, "osl": 444},
 "slo": {"p90_intvty": 50, "p90_ttft": 2.0},
 "candidates": [{
   "id": "pd8-24", "label": "Prefill/decode split, 1:3", "gpus": 32,
   "pd_ratio": [8, 24], "af_ratio": null,
   "pools": [{"role": "prefill", "gpus": 8, "tp": 8, "pp": 1, "ep": 8, "dp_attention": 1, "cp": 1},
             {"role": "decode", "gpus": 24, "tp": 1, "pp": 1, "ep": 24, "dp_attention": 24, "cp": 1}],
                                                   // role: serve | prefill | decode | attention | ffn
   "kv": {"tiers": [{"tier": "hbm", "gb": 5400, "tokens": 3.4e9}, {"tier": "host", "gb": 2048, "tokens": 1.3e9}], "sessions_at_context": 24000},
   "memory_per_gpu": {"weights_gb": 12.1, "kv_gb": 225, "working_gb": 23, "total_gb": 288},
   "curve": [{"conc": 1, "p90_intvty": 410, "tput_per_gpu": 2100, "p90_ttft": 0.21, "usd_per_mtok": 41.2}, ...],
   "at_slo": {"conc": 256, ...} ,                  // the highest-throughput point inside the SLO, or null
   "meets_slo": true,
   "binding": [{"phase": "decode", "resource": "HBM bandwidth", "share": 0.71, "detail": "Each step reads 13.2 GB per GPU at 8 TB/s"},
               {"phase": "prefill", "resource": "Tensor compute", "share": 1, "detail": "..."},
               {"phase": "communication", "resource": "NVLink", "share": 0.06, "detail": "All-to-all for expert dispatch and combine"}],
   "why": "Plain-English paragraph: which resource binds each phase and how this layout answers it.",
   "tradeoffs": ["..."]}],
 "picks": {"latency": "<id>", "throughput": "<id>", "cost": "<id>", "slo": "<id or null>"},
 "calibration": {"source": "InferenceX published curves on the same hardware",
                 "rows": [{"label": "vLLM, DeepSeek-V4.1-Flash, TP4 on 4x H200", "conc": 16,
                           "measured": {"p90_intvty": 114.3, "tput_per_gpu": 26463}, "predicted": {...},
                           "err_tput_pct": 6.2, "err_intvty_pct": 5.9}],
                 "mape_tput_pct": 7.9, "mape_intvty_pct": 9.1},   // null where no measured data exists
 "assumptions": ["..."]}
```
Conventions the UI relies on:
- `tput_per_gpu` counts input and output tokens, as InferenceX does.
- `usd_per_mtok` is list price per million **output** tokens.
- `share` is that phase's fraction of a step.
- `candidates` are sorted best first for the SLO.

### Related changes the app needs from lane P
1. **`/v1/hardware`.**
   - Per GPU: `domain` (for example "NVLink node", "NVL72 rack", "PCIe server"), `domain_size`, `fp8_tflops`,
     `link_gbs`, and `launchable`. A plan-only GPU is analyzed but can't start runs here yet.
   - The rack-scale and AMD entries from the planner's catalog.
   - Until these exist, the app supplies domain sizes for the eight launcher GPU types (`app/src/mock/plan.ts`,
     `DOMAINS`).
2. **The GPU cap as an operator setting.**
   - `RunSpec` still rejects `count > CAP` (422), and `/v1/preview` does too.
   - The app no longer presents any cap, and the count goes up to the domain size.
   - When a chosen deployment exceeds `/v1/hardware`'s `cap`, the app skips the preview. Review then says "This
     launcher's operator runs at most N GPUs at a time" and disables Launch.
   - Request: queue instead of refusing. Drop `cap` from `/v1/hardware` (or report it as `operator_queue_limit`).
   - Request: remove the "over the 5-GPU cap" clause from feasibility verdicts. The app strips it until then.
3. **`RunSpec` fields** the app now sends, which pydantic currently ignores:
   - `slo: {p90_intvty, p90_ttft}`
   - `deployment: {candidate, label, gpus, pd_ratio, af_ratio, pools, plan_version, sample}`, the accepted plan.

   Please store both in `spec.json`, so that phase 0 starts from the user's choice and the report can show it.
4. **The `plan` phase.** When `PHASES` gains it, the app already labels it "Deployment plan". The existing `winner`
   phase is now labelled "Optimization list", so the two don't read alike.
5. **`/v1/runs/{rid}/ledger` has landed.** The Audit tab still reads `arc/app_api.py`'s ledger route. It will move to
   `/v1` once its shape is documented in `docs/api.md`.

### Lane P's planner module as of 2026-12-02 10:00, compared with the proposal
`arc/planner/` exists, but `/v1/plan` is not published yet. Its current result (`search.Plan`) differs from the
proposed response in ways that would leave the Plan screen without data:
- **Curves.** Each recommendation carries one operating point, and curves are per-hardware frontiers. The screen
  overlays each recommended deployment's own predicted curve, so please return `curve` per candidate.
- **Layout.** It returns `layout: {decode: Side, prefill: Side, afd: AFD, host_kv, host_tables}`. The screen draws
  `pools` (role, gpus, tp, pp, ep, dp_attention, cp), `pd_ratio`, `af_ratio` and `kv.tiers` with sizes. Either shape
  is fine, as long as the pool sizes and KV tier sizes are in it.
- **Picks.** It returns role strings ("best latency", "default for the SLO"). The screen expects
  `picks: {latency, throughput, cost, slo}` as candidate ids.
- **Why.** It returns a list of sentences. The screen accepts a string; a list would be joined.
- **Calibration.** It returns `calibrate.fit_summary()`. The screen expects rows of measured against predicted, with
  error percentages and a mean error.
- **Adopted from lane P:** `extrapolated` (why a prediction lies outside the calibration data). The app now shows an
  **Extrapolated** tag on the card and in the table, and a banner in the "why" panel, whenever it is set.

## Status, 2026-12-02 afternoon
- **Done by lane P, and wired in the app:**
  - `POST /v1/plan` in the proposed shape, plus the additions listed in `docs/api.md`.
  - `/v1/hardware` with `domain`, `domain_size`, `max_gpus` and `launchable`, and the rack-scale and AMD entries.
  - The operator limit now queues runs (preview `queue`), instead of refusing them.
  - `RunSpec` `slo` and `deployment`.
  - The compact `result` on RunSummary.
- **Still open:**
  - The Runs list can switch from per-run detail calls to `RunSummary.result`.
  - The Audit tab can move to `/v1/runs/{id}/ledger`.
  - Both are app-side changes.

## Status, 2026-12-02 evening
- **Live on main (3ffcaf8), and read by the app:**
  - `plan` (candidates and curves), `capabilities`, `gates[].signature`, `gates[].negative_control`
  - `jobs` with signatures; `report.limits` and `report.interventions`; `findings`; `kernels[].floor_basis`
- The ledger reads in `app/src/run-extras.ts` now run only for a field the detail doesn't carry.
- One addition the app needs: the plan's top-level `label`, `gpus`, `pools` and `engine` for the chosen deployment.
  The app takes them from the chosen candidate today.

## Requests, 2026-12-02 16:15
1. **`plan.errata`**: known errors in how a plan was computed, set after the fact. A list of strings, or objects
   with `text`. The app shows them as a "Known error in this plan" note on the Plan tab, the Overview's Deployment card
   and the report. The lead's note for `inkling-2-mini-h200x1-1202-160916`: "Computed with a weight-size error
   (48.9 GB assumed, 20.2 GB actual); predictions understate KV capacity. Fixed for later runs."
2. **`cause` on a failed phase**: the exception's final message, for example "The checkpoint you are trying to load
   has model type `inkling2_loop` but Transformers does not recognize this architecture". The phase summary and
   `error` hold the head and tail of the traceback, and both are truncated before that line. The app recognises this
   one case from the summary's text; a `cause` field would cover every case.
