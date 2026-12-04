# The live loop: optimize for the traffic actually served

Nobody knows a deployment's traffic in advance, so the loop does not end at the report. After deployment it watches
the live traffic. When the pattern changes, it runs the loop again on the new pattern. Lesson #22 in
`docs/lessons.md` records this.

## Decisions (lead, 2026-12-02)
- **Two modes, chosen by the user.** *Static*: the user uploads traffic they have already captured, and the run
  optimizes for it. This is `workload.kind = "trace"`, which exists today. *Live*: the user turns on real-time
  optimization (`spec.live.enabled`, off by default). We pick the window, optimize on separate GPUs, and propose the
  new engine.
- **A re-run is a new run linked to the deployed one.** It records the parent run id and starts from the parent
  engine as its baseline. The KB is reused, and the parent's records stay frozen.
- **The re-run budget is a setting.** The default is the parent run's budget cap. The proposal shows it, and the
  owner can edit it.
- **The live engine keeps serving on its own GPUs during a re-run.** A re-run never takes the serving GPUs.
- **Deploying a re-run's engine is a second proposal.** A setting, `live.auto_deploy`, accepts engines that pass both
  gates without waiting for the owner. It is off by default. Every deploy starts as a canary and rolls back
  automatically on a failed check.
- **Two speeds.** Settings that do not change numerics switch at once. Engine and kernel changes go through an
  offline run, the gates, a canary and a rollback rule.

## The core: one trace in, the same replay and metrics out
AgentX already replays recorded agentic sessions through aiperf (`infra/launcher/loadgen.py`), and
`infra/launcher/points.py` and `arc/agentx_metrics.py` compute the metrics. The `trace` branch already replays a
mooncake JSONL file through the same aiperf (`--custom-dataset-type mooncake_trace`). That file format can already
carry everything we need: `session_id` and `delay` give closed-loop sessions with think time, `timestamp` gives an
open-loop schedule, `input_length` and `output_length` give the lengths, and `hash_ids` gives the prefix structure
(the same id means the same synthetic block). With prompt capture on, `messages` carries the real content.

So **every workload becomes a trace file**: the user's upload, or a window of live capture. Lane L1's telemetry
(schema v1, `docs/telemetry_schema.md`) is turned into trace rows by L1's converter, `arc/telemetry_trace.py`: its
`prefix_blocks` become `hash_ids`, and a request continues the session of the latest earlier-finished request whose
blocks prefix its own, which gives the think time. `arc/live/records.py` only validates request records and counts
the rejected ones; it never converts them. The same replay, metrics, gates and reports then run unchanged. Nothing
replays live traffic any other way. Today the planner plans every trace with AgentX's shapes. That changes: it will
read the trace (`planner.workload.from_trace`), so a static upload is planned for what it actually contains.

## 1. Workload profile
`arc/live/profile.py` computes a profile from a trace. The same function serves an upload and a live window, and
it never sees text. The profile holds:

- **Prompt and output tokens**: quantiles p10, p50, p90 and p99, the mean, and a bounded sample. The sample holds
  numbers only and is kept for the drift tests.
- **Prefix reuse**: the share of prompt tokens that repeat an earlier request's prefix, and the uncached prompt
  tokens per request. Uncached tokens are what prefill actually computes.
- **Arrival process**: closed loop (sessions, turns per session, think-time quantiles) or open loop (rate, and the
  CV of inter-arrival times).
- **Concurrency**: requests in flight, weighted by time (p50, p90, max).
- **Prefill/decode token ratio**: uncached prompt tokens over output tokens.
- **Context histogram** in log2 bins. The *long-context share* is the share of requests longer than the longest
  prompt the deployed engine was measured on, so "long" is measured against the engine, not against a constant.
- **Source and quality**: upload or live, the time window, the number of requests and sessions, rejected records
  by reason, the trace's sha256, the schema version, and whether content was captured.

A profile projects into the two schemas that already exist:

- **The spec's workload input**: `spec.Workload(kind="trace", trace_file=..., conc=[...])`. The concurrency points
  are the live p50 and p90 in flight, rounded up to powers of two, the same grid AgentX uses.
- **The planner's workload**: `planner.workload.Workload` with one `Shape(isl, osl, think_s, prefix_hit)` per
  concurrency band.

Profiles are versioned as `profile-<n>` in the live run's ledger stream `live`. Each one is also a KB `measurement`
finding, `workload-profile:<live run>:<profile id>`, with `scope.workload` set to `live:<live run>` and the profile in
`structured.profile`. Its evidence is the
ledger record and the trace file. A newer version names the older one in `supersedes`. Dry runs keep profiles in
their own ledger only, as the KB already requires.

## 2. Drift detection (`arc/live/drift.py`)
The detector compares each window of live traffic with the **reference profile**: the traffic the deployed engine
was actually measured on. That is the run's own replay, read back from aiperf's per-record export
(`profile.from_aiperf`, the same `profile_export.jsonl` that `points.py` scores), whatever the workload kind,
AgentX's corpus included. On an AgentX c4 replay it reads 150.6k-token prompts, 921-token outputs, 17.9 s think time
and 93% reuse, which agrees with the planner's AgentX table.

**Dimensions (m is the number actually tested, up to 7).** Each is compared per request, on a log2 scale where
noted:
1. prompt tokens (log2)
2. output tokens (log2)
3. uncached prompt tokens (log2)
4. prefix-reuse share
5. think time, from the turns that continue a session (log2)
6. the gap between session starts (log2), tested only when both profiles are open loop. In a closed loop, a window
   that cuts long sessions sees each one "start" at its edge.
7. requests in flight across the whole deployment, from the records' own arrival and duration (log2).
   `in_flight_at_arrival` counts one replica only.

In a live window, reuse is the engine's own `reused_prefix_tokens`, which covers what earlier requests of the whole
process sent. The window's trace can't see the turns before the window began, so it would count every cut session's
next turn as entirely new.

**A window drifts only when the change is both real and material.**

- **Real.** A two-sample Kolmogorov–Smirnov test on each dimension (exact statistic, asymptotic p-value), with a
  Bonferroni correction over the m dimensions. The per-window false-alarm rate is derived from one owner setting,
  `false_trigger_days` (default 30, meaning at most one false re-run proposal a month):
  `alpha_window = (W / T)^(1/k)`, where W is the window length, T is `false_trigger_days` and k is the hysteresis
  count. Each dimension uses `alpha_window / m`. With W = 900 s and k = 2, `alpha_window` is 0.019.
- **Material.** The median or p90 of a length or time dimension moves by at least `shape_shift` (default 1.5x).
  This is the step at which the published AgentX table (`planner/workload.py`) gives a load its own row: c4 to c16
  differ by at most 1.26x and share one steady state, while c1 and c2 differ by 1.5x and get separate rows. A
  dimension with no length or time scale is tested differently:
  - **Concurrency** is a log2 dimension like the lengths, with the same `shape_shift`. It is also material when its
    p90 exceeds the largest concurrency point the engine was measured at (the envelope).
  - **Long-context share** is material once it reaches 1 − (the SLO percentile), which is 10% for p90 SLOs. At that
    share, the p90 metrics are decided by traffic the engine was never measured on.
  - **Regime flip** (not built yet). From the sampled scheduler steps: the prefill share of step time crosses 0.5
    by more than z times its binomial standard error, at the same alpha. The time accounting already defines the
    regime as the phase that holds the most time.

**Minimum sample.** A window counts only if it holds `n_min` valid requests: the smallest n at which the KS test,
at its alpha, can see a material shift against a reference of N requests. That is the smallest n with
`c(alpha)^2 * (1/n + 1/N) <= D_mat^2`, where `c(alpha) = sqrt(-ln(alpha / 2) / 2)`. For n = N this is
`2 * (c / D_mat)^2`. `D_mat` is the KS distance between the reference sample and the same sample
shifted by `shape_shift`. It is computed from the data, so a narrow reference needs fewer requests than a wide one.
For a log2 spread of 1 to 2, this comes to roughly 120 to 470 requests. The floor is 100 requests, so the p90 rests
on at least 10 tail requests. The reference must clear the same bar.

**Garbage.** Every record is validated: no NaN or inf, no negative values, required fields present, cached ≤ prompt,
reused ≤ prompt, output ≤ max_tokens, session links as text, and no duplicate request ids. Records are written when a
request finishes, so arrival order is not checked. Records the writer dropped count as lost, in the window in which
their file closed. A window is read only once its longest request can have finished: t1 plus the longest `e2e_s`
seen plus the writer's rotation period. A rejected
record is counted by reason and never enters a profile. A window whose rejected share exceeds `D_mat / 2` is
**untrusted**. A loss of that size could shift the distribution by at most that much, so dropped records cannot
manufacture a material shift. Untrusted windows never count toward a trigger. After k of them in a row, the detector
raises a `telemetry_degraded` alert, not a drift alert. That includes windows with no lines at all, which means a
stopped writer. A window with only the writer's file headers and footers means no traffic: it is recorded, counts as
no evidence either way, and raises nothing. If the folder itself can't be read, it raises `live_unreadable`, and the app shows
"could not read", never the old profile. A reference too small for any window to show a material shift is reported
once, as `reference_too_small`.

**Hysteresis.** A trigger needs k = 2 consecutive trusted windows that drift. Disjoint windows from stable traffic
are independent, so a false trigger has probability `alpha_window^k` per window, which is where the alpha formula
comes from. Once the detector triggers, it latches. It opens exactly one alert and one proposal. Further drifting
windows update the alert (`alert_updated`); they do not open new ones. The proposal's trace is fixed when it is
proposed. A redirect asks for a new one, and a veto acknowledges the traffic as it is by then. The alert ends with a `drift_cleared` record
after k trusted windows inside the clear threshold, which is half the enter threshold on a log scale:
`sqrt(1.5) = 1.22x`. A Schmitt-trigger pair like this cannot flap at the boundary. The detector re-arms only against
a new reference: a newly deployed engine's profile, or a profile the owner vetoed. A vetoed profile is acknowledged,
so the same traffic never raises the alarm twice.

**Slower than its own baseline on the same traffic.** Requests are stratified by prompt-length bin, concurrency
point and settings id. In each stratum the detector compares live p90 inter-token latency and p90 TTFT against the
deployed engine's baseline in that stratum, which comes from the first trusted windows after deploy. Each stratum
needs at least `floor_n` requests on each side. The thresholds are the speed gate's own rule (`judge`,
practical-v1):
- **Interactivity** is pooled as the gate pools concurrency points. It is a request-weighted geometric mean of the
  strata, and a loss of 3% or more counts only when Stouffer's combined Mann–Whitney z is significant at
  `alpha_window`.
- **p90 TTFT** counts as the gate counts it, at any point. A rise above 10% in any stratum counts when that
  stratum's own test is significant after Bonferroni over the strata.

A regression held for k windows is a `regression` alert.
If a settings switch preceded the regression, the fast loop reverts it first. Otherwise the run proposes a re-measure:
an offline replay of the window on the current engine, which separates an engine or environment fault from a change
in traffic.

## 3. Window choice (the rule)
The window the re-run optimizes for must meet all four conditions:
- It starts at the first drifting window of the trigger and runs contiguously to now.
- It is **stable**: no sub-window differs from the pooled window, by the same real-and-material test.
- It is **long enough to measure**: at least the replay duration (the run's `workload.duration`, never under 900 s,
  which is the harness's shortest valid replay), and enough requests that the replay at its highest concurrency
  point never repeats a session: `requests >= conc_max * duration / mean_turn_period`.
- It is **trusted**.

While a window is still too short, the proposal shows "collecting: x of y requests". A window that is not stable
restarts at the latest change point. The window's own rows, anonymized, become the re-run's trace (session ids
re-mapped, hash_ids synthesized from the reused-prefix structure). The trace is not resampled.

## 4. Two speeds
- **Fast loop (settings).** It keeps a table of gated settings points (settings id → config and env), each measured
  per concurrency point. A point may switch at run time only if two things hold. First, every key that differs from
  the current point is declared `numerics: "invariant"` in the capability registry (`arc/kb/registry.py`): scheduling
  keys that change only which requests share a step and when, never kernels, precision, quantization or speculative
  decoding. Second, both points passed the fidelity gate. A key with no declaration never switches. The loop switches
  to the best point for the live band only when the band has held for k windows and the point's measured advantage
  is at least 3% (the gate's rule). After a switch the regression check compares live traffic against that point's
  measured expectation and reverts the switch if it does worse.
- **Slow loop (engine).** On a drift alert it proposes a re-run: a child run on the window's trace, as described below.

## 5. Safety
- **Gates.** A re-run is an ordinary run, so its engine passes the same fidelity gate. The speed gate on the new
  profile needs one change, which is not built yet: the child's engine phase must start from
  `spec.origin.parent_commit`. Then round 0 is the current engine on the new trace, and `judge()` compares every
  candidate against it. Approving the proposal launches `proposal.launch_spec`, which puts the trace inline so
  `runs.create` stores it with the child, where the replay reads it.
- **Canary.** `drift.canary_window` gives each window's verdict to lane G5's `arc/release.py`, as
  `{trusted, no_worse, regression, error_rate_higher, crashed, why}`.
  - The canary share is derived, not fixed: the smallest share that collects `n_min` requests per window at the
    live request rate, capped at `live.canary_max_share` (default 0.5).
  - The canary and the current engine are compared on the same live traffic, by stratum, with the same rule. A
    stratum is a prompt-length bin and a per-replica load bin, never the settings id, because each side carries its
    own release id.
  - A canary whose replicas never run at the current engine's load has nothing to compare, so it is never promoted
    on that basis.
  - The canary is promoted after k trusted windows in which it is no worse than the gate allows.
- **Rollback.** Rollback is automatic and immediate on a regression by the gate's rule, a higher error rate
  (binomial test at alpha), or a crash. Every rollback is a `rollback` alert with its reason and time, not only a
  change of status.
- **One deploy at a time per engine line** (lead). An engine line is the live run whose traffic an engine serves:
  the deployed engine and every child re-run whose `spec.origin.live_run` names that live run. A deploy never starts
  while another deploy or canary on the same line is in progress.
- **A rollback always wins** (lead) over a pending deploy, whoever approved it. A deploy approved during a rollback
  waits for the rollback to finish, then needs a fresh canary.
- **A failed gate or canary.** The current engine stays. The child run's report states why. The parent's alert gets
  the outcome "re-run did not beat the current engine; keeping it". The profile becomes acknowledged, so the same
  traffic does not start a loop of re-runs.

## 6. Steering, and what the app reads (for lane U, through the lead)
Live optimization is a **live run**: a run whose spec names the deployed run (`live.deployed_run`) and whose only
phase is `watch`. Because it is a run, its proposals, steering requests, stop and alerts use the existing machinery
without a parallel system: the `proposals` stream, `arc/api_steering.py`, `Orchestrator.check` and `runs.alerts`.
It adds two proposal types:

- **`rerun-<n>`**. Edits: conc points, budget, timeline, SLO, lanes and window. Approve starts the child run. *Hold*
  keeps the proposal open with status `held` and clears its auto-accept deadline (`until: null`), while the profile
  keeps refreshing. Hold applies only to `rerun` and `deploy`. Veto acknowledges the
  profile. Redirect adds text and an edit.
- **`deploy-<n>`**. Edit: the canary share, up to the cap. Approve starts the canary. Veto keeps the current engine.
  `live.auto_deploy` decides whether passing both gates is enough to deploy without the owner.

Stop works in every phase of both the live run and the child run, through the existing control stream. The fields
the app reads:

- **Profile** (live and reference, same fields and units): `id`, `version`, `window {t0, t1}`, `requests`,
  `sessions`, `source` (`upload` | `live`), `rejected {reason: n}`, `trusted`, `content_captured`, every
  distribution listed in section 1, and `engine {run, commit, settings_id}` for the engine it was optimized for or
  observed on. An unreadable source is a `live_unreadable` record, never a stale profile.
- **Alerts**, in the live run's `alerts` stream (agreed with lane P). The record's kind is its type (`drift`,
  `regression`, `telemetry_degraded`, `live_unreadable`; G5 writes `deploy` and `rollback`), and `runs.alerts()`
  derives `type` from kind. Each carries `alert_id` (the reader sets `id` itself), `title`, `summary`,
  `measures: [{name, ref, live, threshold, p_value, effect, ...}]`, `window`, `reference_profile` and `live_profile`,
  with no NaN. An `alert_closed` record names the alert as `alert`, with `type` and `why` (`drift_cleared`, `vetoed`,
  `rebased`, `readable again`, `k trusted windows in a row`). `runs.alerts()` returns it as that alert's resolution,
  and the alert stays in the list. Everything else the loop records (`profile`, `window`, `alert_updated`,
  `proposal_waiting`, `reference_too_small`) goes to the `live` stream (`drift.STREAM`).
- **Re-run proposal**: `type: "rerun"`, `status`, `rationale`, `alert`, `profile`, the child `spec` (workload, conc,
  budget with `budget_source: "parent_default" | "live_setting" | "set"`), `plan` (the planner's pick and predicted gain on the new
  profile), the edit schema (`steering.edit_schema("rerun")`), and `child_run` once started. The parent lists its
  re-runs: `runs.children(rid)` reads the children's `spec.origin.parent`.
- **Deploy proposal**: `canary {share, started, compared, windows, result}`, every rollback with its reason and time,
  and the `auto_deploy` setting with who set it and when (a `live_setting` record).
- **Where the app reads it** (proposed): `/v1/runs/{id}` gains a `live` block: `reference_profile`, `live_profile`,
  `settings` (with `live_setting` records), and `children` for any run. `spec.LIVE_PHASES = ("watch",)` is a live
  run's phase list, and `PHASE_TITLES["watch"]` describes it.
- **Tests.** Each control's test, in the names the app checks, lives in `arc/tests/test_steering_live.py`.

## 7. Where each piece lives (reuse, not a parallel system)
| Piece | Where | Reuses |
|---|---|---|
| Telemetry → validated records; records → trace | `arc/live/records.py`; L1's `arc/telemetry_trace.py` | L1's schema v1; the mooncake fields aiperf reads |
| Profile, with its projections | `arc/live/profile.py`; `planner.workload.from_trace` | `spec.Workload`; the planner's `Shape` |
| Drift and regression detection | `arc/live/drift.py` | the gate's speed rule (`judge`), its alpha and its k |
| Re-run proposal record and child spec | `arc/live/proposal.py` | `RunSpec`; the planner API (`plan_api.plan`) to check the plan |
| Watch phase, inner loop, canary | `Orchestrator.p_watch` → `arc/live/watch.py` | `steering.Steering.propose`, `check()`, ledger, anchor |
| Profiles in the KB | `kb.Finding(kind="measurement")` | the KB's store, evidence and supersedes |
| Replay | `infra/launcher/loadgen.py` trace branch | aiperf, `points.py`, `agentx_metrics.py`, unchanged |
| App | lane U | the proposals, alerts and steering APIs above |

## 8. Faithfulness: prompt capture (`live.capture_prompts`, off by default)
Without prompt capture, the replay uses aiperf's synthetic content: the lengths, sessions, think time and prefix
block structure are real, and the tokens are not. Some measurements depend on the tokens:
- speculative-decoding acceptance, and with it every decode-speed number when a drafter is on;
- MoE expert routing balance, and with it every step time on MoE models;
- the prefix-cache hit rate, which a replay reproduces only at hash-block granularity.

Every report and proposal built from an uncaptured trace says exactly which of its numbers are approximate. With
capture on, the engine stores prompts by reference, and the trace carries `messages`. The fidelity gate is
unaffected either way, because it uses its own fixed prompts.

## 9. The live loop, running (2026-12-03)

One process per deployed run does everything: `python -m arc.live.loop <run>`. It holds the run's lock and writes the
run's own ledger. Each turn:

1. **Pull.** New record files come from the Modal volume to `runs/<run>/live/telemetry` (`arc/live/pull.py`). A closed
   file is copied once. It is used only if its size, its sha256 (computed on the volume by a small CPU function) and
   its own record count all agree. Nothing is deleted anywhere.
2. **Watch.** A window closes once its longest request can have finished. It is profiled and tested for drift
   (`arc/live/watch.py`, `arc/live/drift.py`).
3. **Re-run.** A drift proposal holds the window the product picked. With `live.auto_rerun` on, the re-run starts by
   itself as a child run. `live.rerun_kind` says which kind:
   - `settings` (default): the deployed engine's settings, re-tuned on the new traffic (`arc/live/retune.py`). The
     deployed engine is measured first. Then settings near it, one at a time; what changed in the traffic says which
     come first. The best one that passes the gate is measured again, and only passing twice counts.
   - `engine`: a whole run of the loop, agents included, starting from the deployed engine's commit.
4. **Gate** (`arc/live/gate.py`). Default, `live.gate: owner_rule`: the benchmark score at most 0.5 points below the
   reference engine's (vLLM) on the same questions, and at most 0.5 below the deployed engine's; the owner's SLO; no engine
   failure; and a real speed gain. The fullest question set the run has is used, and the record says when it is too small
   to tell 0.5 points apart (200 questions are; 1,319 are enough). `deployed_only` compares with the deployed engine
   alone. It is for drills, and its records say "NOT the owner's rule".
5. **Canary.** With `release.deploy` and `live.auto_deploy` on, the gated release is deployed beside the current one.
   It gets `canary_max_share` of new sessions (one half unless the owner sets less). How it is judged: "The canary's
   judge", below.
6. **End.** `release.windows_k` good windows in a row promote it. The first bad window, a crash (three failed checks in
   a row), the kill switch or an owner's rollback take it out. The side that lost is stopped, and can be redeployed.
   After a promotion, the traffic it was tuned for is the new reference. After a rejection, the traffic is known and
   starts no second re-run.

**Static mode.** `python -m arc.live.retune static <run> --trace FILE` (the user's trace) or `--telemetry FOLDER`
(recorded traffic) makes the same child run with the same gate. Nothing is deployed.

**The front door** (`arc/live/frontdoor.py`) is the one address clients use. It runs on this computer and needs a bearer
token. `python -m arc.live.frontdoor kill <run> --reason ... [--release ID]` stops all traffic, or one release's, within
a second. `resume` lifts it. A kill file that can't be read counts as a kill.

**Auth** (`arc/serving_auth.py`). A release is a Modal Server, which refuses a request without credentials. Requests
carry the owner's proxy token if `state/serve_auth.json` holds one, else a five-minute token made from the operator's
Modal login. No credential is created in the owner's account. Checked on a CPU app on 2026-12-03 at 00:46: no
credentials 401, a made-up proxy token 401, a wrong bearer token 401, the login token 200.

**GPU lease and cost.** A deployed release's lease is held by a process of its own (`arc/live/holder.py`) until Modal
shows the app stopped, so it survives the process that deployed it. Its bill and its lease count for the run
(`arc/spend.py`).

**Settings** (`spec.live`): `enabled`, `window_s` (60 s or more), `min_replay_s` (new traffic to collect before a
re-run), `auto_rerun`, `rerun_kind`, `rerun_jobs`, `auto_deploy`, `canary_max_share`, `canary_max_windows`. All the
`auto_` settings and `release.deploy` are off by default.

### The canary's judge (`arc/live/drift.py`, `canary_window`; written 2026-12-03 06:36 to 06:45)
Written after the canary of 0638c97 could not be judged, and before any run used it. New sessions go to the canary at
random, with a fixed share. So the two sides are compared session by session, whatever load each engine then runs at.

| Step | Rule |
|---|---|
| Who counts | sessions that began while both served; earlier conversations stayed where they were by rule, not by chance |
| Is the split fair? | an exact binomial test of the sessions against the configured share |
| Failures | engine records (failed or aborted) and the front door's own counts; either one higher than the current engine's, at alpha |
| Other replies | reply length moved 1.5 times or more, and really so (KS test): another behaviour, so worse |
| Slower | the gate's limits (first token p90 +10%, interactivity p90 -3%, by prompt length) and a rank test over sessions |
| No worse | a fair split at an equal share, 100 new sessions on each side, and none of the above |

Windows are added up until there is a verdict. A window with an uneven split is thrown away and counting starts again.
A share under one half is the lighter load: it can take a canary out and promotes nothing. Promotion needs two verdicts.

**Rates stated before any live run.** Measured on 40 minutes of recorded traffic, 300 random splits each
(`arc/tests/test_live_judge.py`; the recording, numbers only, is in `arc/tests/fixtures`):

| Planted in the canary's half | Right verdict | Wrong verdict, per look |
|---|---|---|
| nothing (the same engine) | no worse | called worse at most 4 in 300 (measured: 0) |
| first token 25% slower | worse | called no worse at most 3 in 300 (measured: 2) |
| first token twice as slow; tokens 10% or 25% slower | worse | 0 in 300 |
| 3% or 10% errors; replies cut to a third | worse | 0 in 300 |
| 1% errors | worse | no verdict of "worse" in 13 of 300 |
| much faster, nearly idle | no worse | 0 in 300 called worse |
| 40% of the sessions instead of 50% | no verdict | passes as fair at most 15 in 300 (measured: 6) |

At the limit itself (first token exactly 10% slower, tokens exactly 3% slower) the judge is close to a coin toss.
A promotion needs two looks, so a wrong one is about the square of these rates if the looks are independent.

### What can end the watching process (read through 2026-12-03 07:16)
| Where | What ends it |
|---|---|
| Start | another process holds the run; the run's ledger was tampered with; live is off; the engine's own measurement is missing or has no per-request export; `live/state.json` is not JSON; the front door does not start within 20 s |
| A turn | a tampered ledger; the owner's stop; 10 failed turns in a row (each is logged and recorded) |
| End | the state or the ledger can't be written (a full disk) |

Not endings any more: Modal or the network failing once in any step of a turn; a deploy that breaks; a budget or time
limit at a deploy; a bad request in the control stream; an unreadable kill file (it counts as a kill).

### Proof on live GPU traffic (2026-12-03, Inkling-2-Mini, 1x H200, synthetic traffic)
Run `live2-inkling-1203` and its child `inkling-2-mini-h200x1-1203-014639`, in the folder of branch `lane-live2`. Times
are from the ledger.

| Time | What happened | Who |
|---|---|---|
| 01:24:40 | first engine deployed behind auth (prefix cache off) | a person asked |
| 01:34:41 | chat traffic judged calm (470 requests) | the loop |
| 01:37:48 | the traffic changes from chat to agent | the test |
| 01:43:43 | drift alert, after two changed windows; "collecting: 742 of 1,056 requests" | the loop |
| 01:46:39 | it picks its own window (1,245 requests) and starts a re-run | the loop |
| 02:11 to 02:42 | four measurements; prefix cache passes the gate twice, max_batch 128 is refused | the loop |
| 02:42:22 | it builds the release and deploys it as a canary; 50% of new sessions from 02:51:23 | the loop |
| 03:05:46 | verdict "worse" (first token 2.0 times slower); traffic back in the same second; rolled back | the loop |
| 03:08:09 | a planted bad release (two requests at a time) takes 50% | a person planted it |
| 03:16:39 | verdict "worse" (first token 12.4 times slower); traffic back; rolled back | the loop |

The ledger, the app's alert list and the front door's log agree on every step. A promotion was not proven in this first
proof; it came later that morning, at 07:44:15 (below).
**The gate that night was `deployed_only`.** Under the owner's rule the release would have been refused: 94.5 against
vLLM's 96.5 on 200 questions. The watching process was restarted by a person nine times (six before the change in traffic, three during the canaries), to load fixes that the live
traffic showed were needed; each is in the ledger.

**The promotion test (2026-12-03, 05:10 to 05:36): refused, so a promotion was still not proven then.** The candidate was the
Inkling engine 0638c97 (the freeze 09bc1f3, traffic recording and the H200 setting), prefix cache on. The gate was the
owner's rule, with two decisions made before any result: at most 0.5 points below the deployed engine, and HumanEval
counts. Run `inkling-2-mini-h200x1-1203-051019`.

| Check | Candidate | Current engine | Result |
|---|---|---|---|
| GSM8K, 1,319 questions | 1,271 (vLLM 1,270) | 1,270 | pass |
| p90 tokens/s per user | 10.6 | 8.5 | 24% faster |
| p90 first token | 11.0 s | 8.8 s | 1.24 times slower; 1.10 is allowed: **refused** |

One measurement each (299 and 248 requests); throughput was 27% higher. vLLM's GSM8K count is 1,270. HumanEval (157
against vLLM's 153, a pass) was not reached. Nothing was deployed, and the rule was not changed after the result. The
files show that the typical first token got faster (1.9 s against 3.4 s) and the slowest tenth got slower, mostly in the
first minute, when all 16 conversations start together. They do not show why.

**Both speed gates of 2026-12-03 measured the wrong traffic.** In a conversation, a captured request already holds the
earlier turns, and the load tool (aiperf) adds them again. The replayed prompts were 9,848 tokens on average, and the
captured ones 3,913 (the first turn is right; by the sixth it is 27,387 against 5,708). So the speed numbers above, and
the prefix cache's two passes at 02:27 and 02:42, are not about the captured traffic. The scores, the live canary
verdicts, the rollbacks and drift detection do not use a replay and stand. **A re-run now checks its replay against the
captured traffic and refuses a measurement that differs by more than 10%** (`arc/live/measure.py`, `replay_error`).
That makes a multi-turn re-run refuse until the replay sends only the new part of each turn, which is **not built yet**.
Replays of one-turn traffic were not checked on this; AgentX replays use another file format and were not checked either.

Proven that morning on a GPU: a rollback by id that redeploys a stopped release (asked 05:10:15, serving and checked
05:12:03, from its own launcher commit 99874cb).

**The canary of 0638c97 (2026-12-03, 06:22 to the end of its window limit): not promoted.** The gate, with the replay
repaired, passed it under the owner's rule at 06:16:25 (run `inkling-2-mini-h200x1-1203-055405`): first token p90 0.68
and 0.71 s against 2.22 s, 32 and 35 tokens/s per user against 18, GSM8K 1,271 against 1,270, HumanEval 157 against
vLLM's 153. On live traffic it served with no failed request, and its first token p90 was 0.25 s against 2.2 s (first
five minutes). The old judge could not say so: the canary was so fast that it ran nearly idle, so no load matched, and
it got 93% of the current engine's requests where the rule asked for 95%. The rule was left as it was, and the loop
ended the canary itself. What it recorded is in the ledger of `live2-inkling-1203`.

**Pre-registered rerun of that canary** (written 2026-12-03 06:53, before it ran, with the new judge).

| What | Fixed before the start |
|---|---|
| Candidate, current engine | release rel-fdce5165b79e (engine 0638c97), release rel-6a0dcb711494 |
| Gate | the verdict of 06:16:25 under the owner's rule; not repeated |
| Traffic | 32 agent users, as before; 50% of new sessions to the canary |
| Looks | every 120 s, at most 20; the canary serves at most 45 minutes |
| Passes | two "no worse" verdicts in a row: promoted |
| Fails | the first "worse" verdict, a crash, or the kill switch: taken out |
| Otherwise | not decided: taken out, and reported as not decided |
| Changes after the start | none |

**First start, 07:09:37: it did not run.** The watcher crashed at about 07:12:30, before the canary had a share or a
request, so nothing was seen and no look was taken. Modal refused a login token for an app it did not know yet, and the
readiness check did not expect that. What changed for the second start: such a release counts as not ready; a deploy
that breaks stops its app; one failed turn does not end the watcher; ending a canary that breaks is tried again; a
request that can't be read is refused once. None of it is in the judge, the gate or a limit: it decides only whether the
watcher is running, so it can't change a verdict. Everything in the table above stays as it was.

How often the rule decides at that traffic rate (76 new sessions a minute, measured live). 300 simulated canaries each,
with sessions drawn from the recorded traffic, within 12 looks (`infra/live/judge_power.py`; they assume that sessions
do not slow each other down):

| Canary | Promoted | Taken out | Not decided |
|---|---|---|---|
| much faster, as 0638c97 was live | 300 | 0 | 0 |
| the same engine | 300 | 0 | 0 |
| first token exactly 10% slower (the limit itself) | 91 | 209 | 0 |
| first token 25% slower; tokens 10% slower; 3% errors | 0 | 300 each | 0 |

**What a promotion means: not worse, by the stated limits. It does not mean better.** The same engine is promoted too
(300 of 300). The gate is what asks for a gain. A promotion takes 6 looks, 12 minutes, in at least nine of ten cases (at most 12 looks), plus about 2 minutes for the
last records to arrive. Known limit: at the gate's own limits the judge is close to a coin toss. The recorded canary of
06:22, read again by the new judge, would have been promoted at the sixth look; that is a description, not a result.

**Second start, 07:17:11 (code 29337a9): promoted at 07:44:15 by the loop, at the sixth look.** Nothing was changed
between the start and the end.

| Time | What the ledger holds |
|---|---|
| 07:30:51 | the canary takes 50% of new sessions |
| 07:38:11 | no worse: p90 first token x0.16, p90 interactivity +401.5%; new sessions: canary 294, current 242 |
| 07:44:15 | no worse: p90 first token x0.16, p90 interactivity +420.1%; new sessions: canary 292, current 240 |
| 07:44:15 | promoted; the old engine's app is stopped at 07:44:16 and all traffic goes to the new engine |

No request failed while the canary served or after the promotion. 30 requests in flight ended as 502 at 07:44:58 to
07:44:59, because the test was being shut down; they are in the front door's log and not in the client's.

What to know before relying on it:
- **The split was only just called fair.** The judge counted 55% of new sessions on the canary in both verdicts. A fair
  split does that 1.4% and 1.3% of the time; below 1% the rule starts the canary over. Both together: 0.16% (two-sided).
  The front door counted 626 to 542 over the whole canary (1.5%, two-sided). In the 06:22 canary it was 877 to 1001, the
  other way (0.45%). The cause is not known. A judge that counts sessions as independent coin tosses may be wrong here.
- **The speed gap is larger than the gate's.** The gate measured 32 and 35 against 18 tokens a second for each user;
  live, interactivity was five times as high. Not explained. Both engines had half of the traffic each.
- The traffic had the same generator and settings as before, not the same requests: the generator also uses the clock,
  and the seed was 17 (13 in the crashed start, 11 at 06:22).
- The new judge was built after the 06:22 canary had ended undecided, and its simulation draws on recordings of it. Its
  rule was fixed before this run, but the candidate was already known to be fast.
- One canary, one candidate, one kind of traffic.

What live traffic showed that tests had not, all fixed: the serving app could not be deployed at all (Modal refused its
image); a concurrency replay's own pacing looked like a change in traffic; the front door opened a connection per
request and could wait 137 s to connect; one canary window never had enough comparable requests; a restart dropped the
canary's share; a very slow canary escaped the comparison; a rollback to a stopped release would have waited 30 minutes.

## 10. Status of the parts (2026-12-02, branch `lane-l2-loop`; what section 9 added since is marked)
Built and tested on synthetic telemetry (`arc/tests/test_live.py`):

- `arc/live/records.py`: validates L1 schema v1 request records, counts every rejection by reason, and reads a window
  from the telemetry folder. Torn `.part` lines and the writer's dropped records count as lost data.
- `arc/live/profile.py`: builds a profile from a trace, projects it into `spec.Workload(kind="trace")` and the
  planner's shape, and stores it as a KB measurement. It also builds the reference profile from the run's own
  aiperf export.
- The planner now reads traces: `planner.workload.from_trace` and `api._workload`. Its cache is keyed by the trace's
  content.
- `arc/live/drift.py`: the real-and-material test, `n_min`, the trust rule, a latched alert that clears at half the
  threshold, acknowledged (vetoed) profiles, and the latency check against the engine's own baseline.
- `arc/live/watch.py`: windows in, records out. It applies the window rule (a contiguous stretch, holding at most
  twice the replay), writes the trace, builds the proposal, and keeps a restartable `snapshot()`.
- `drift.canary_window`: the per-window canary verdict for lane G5's release step.
- An independent review of the branch found 25 problems, the worst being that the child's trace could not reach
  its replay and that window edges faked reuse drift. Each one is fixed and pinned by a test, or listed below.
- `arc/live/proposal.py`: the child spec (with `origin`), the planner's check, and the `approximate` list.
- `spec.Live`, `spec.Origin`, `LIVE_PHASES`, `PHASE_TITLES["watch"]`, and `runs.children(rid)`.

Not built yet:

- (built 2026-12-03) The child's engine phase starts from `spec.origin.parent_commit`.
- The replay of a window misses the earlier context of sessions already running when the window began. That costs
  about 1.4 points of reuse in the dry-run test, and `prefix_hit` is listed as approximate. L1's converter now
  offers `to_trace(..., warm_ms=...)`, which adds one warm-up row per cut session. Using it first needs the scorer
  (`infra/launcher/points.py`) to leave out `warm-` sessions.
- The regime-flip dimension from sampled scheduler steps.
- Known undercounts:
  - In-flight counts only the window's own records, so requests still running from before t0 are missed for the
    first few seconds of each window.
  - Aborted and failed requests are not counted in flight.
  - A `.part` file that never closes, because its writer crashed, never has its losses counted.

- `Orchestrator.p_watch`. Built instead: the process in section 9, on the deployed run itself. It writes proposals to the
  `proposals` stream itself; `Steering.propose` (hold, redirect, edits) is not wired to it.
- (built 2026-12-03) The completeness grace for a window.
- The settings table and run-time switching.
- (built 2026-12-03) The canary and rollback actuator, with the router.
- The live run's report.
- A live run past 168 h: `timeline_h` caps a run, so a live run currently ends there.
- Lane S: the steering types `rerun` and `deploy`, `hold`, `auto_deploy`, and their tests.
- Lane P: the alert kinds in `runs.alerts()`.
- Lane U: the app.

## Live traffic from the gateway's metering (arc/live/traffic.py, 2026-12-04)

The owner's v4 ("new benchmark or continuous traffic comes, this happens recursively") for a launched model. The engine's
telemetry is one source of live traffic (above). The launch endpoint's front door (infra/launcher/gateway.py) is a
second one that every launched model has: one record per request after its last byte, on the volume
`arc-launch-gateway` under `/usage/<container>.jsonl`.

**What a record gives.** Each record has:
- the end time;
- the key;
- the model and the status;
- the engine's prompt, cached and output tokens;
- seconds to the gateway's first byte from the engine, and seconds in all;
- the price card's charge.

The start is the end minus the total. What a record does not give:
- **The time to the first token.** On a stream, the first byte can be the role chunk the engine sends before its
  first token. `first_byte_s` is therefore reported under that name, never as TTFT. The per-token time is (total −
  first byte) / (output − 1), streams only.
- **A session id.** Each key stands for one session.

**What the app does.**
- `pull`: copies the records into `runs/<line>/usage/`. It writes one file per pull, append-only, and keeps each
  request once.
- `requests`: validates them. A record without times, with duplicate ids, with bad counts, or with cached above
  prompt is counted by reason and kept out of the profile.
- `hourly`: per hour of arrival:
  - requests and errors;
  - new prompt tokens (prompt − cached);
  - context depth (the whole prompt);
  - output tokens;
  - requests in flight, weighted by time;
  - the cache hit rate;
  - the latency the meter has.

**The test against the benchmark the release was gated on.**
- **Reference.** The deployed release's own measured load: `release.json`'s `measured_job`, read through its
  per-request records (`profile.from_aiperf`). That is the AgentX trace as it was actually sent.
- **Method.** Each hour is a live window (`live_profile`, the same schema as section 1). `drift.compare` tests it
  against the reference.
- **Bound, stated in every record.** A change counts only when it is both real and material:
  - real: KS at `alpha_window` (from `false_trigger_days`, k = 2, one-hour windows: 0.037), with Bonferroni over the
    dimensions;
  - material: a median or p90 moved 1.5x, or concurrency went past the measured envelope.
- **Outcome.** Two consecutive trusted hours that drift record `traffic_shift`, followed by `rerun_planned`; otherwise
  the run records `traffic_checked`. Both go in the line's `live` stream.
- **The planned re-run** has four parts, all recorded:
  - a benchmark built from the live trace's shape: lengths, arrivals and the key as the session, numbers only, under
    `runs/<line>/live/trace-*.jsonl`;
  - the sweep at the live concurrency range: the time-weighted in-flight p50 to p99, on the powers-of-two grid;
  - the lever loops on it;
  - the same gates.
  Each load's prediction goes on the ledger before anything runs. Nothing starts until the owner approves or
  `spec.live.auto_rerun` is on.

**The Insights screen's route.** `GET /app/models/{slug}/insights` returns, for each launch line of the model:
- traffic per hour;
- latency percentiles, with the note above;
- errors by status;
- the keys;
- cost per 1M tokens from the bill: the serving apps' (`arc-rel-*`) billed hours that metered traffic, over the
  tokens metered in them. The hours billed with no traffic are listed apart;
- the shift status.

**First live check (2026-12-04 05:52, the private endpoint, release rel-18d40a390221, setting release-farfa-fsl).**
- Records: 20, from the owner and smoke keys, all status 200, none rejected.
- Hours: 08, 12 and 13 UTC, with 6, 9 and 5 requests.
- Requests: 18-26 prompt tokens, 1-64 output tokens, no cached tokens. At most 1 request was in flight.
- Latency: first byte 1.1 ms (median); per output token 4.0 ms (median, 7 streams).
- Shift verdict: `traffic_checked`, "no hour has the requests a material shift needs". Each hour needs 145 requests
  against this reference; the most any hour had was 9.
- Cost from the bill: 3.79 USD for 1,211 metered tokens in 2 hours, that is 3,128.79 USD per 1M tokens, plus
  29.81 USD over 8 billed hours with no traffic. A private test's volume prices nothing: the figure will mean
  something once the endpoint carries traffic.
