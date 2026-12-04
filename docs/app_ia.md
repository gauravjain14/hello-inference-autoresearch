# The app: what a provider's engineer does with it, and the screens for each

The owner, 2026-12-04 05:20: "it's not a dashboard, it's an actual web app ... a long running recursively improving
autoresearcher that should be a professionally developed app. Have all the features as the user would need to launch,
monitor, intercept and what not. Essentially think if baseten and together and the others were completely adopting this
for new launches, how would the app look like."

This document maps the jobs to screens, and each screen to the API that serves it or the API still missing. The visual
language is docs/design_direction.md.

## What the platforms give an engineer today (read 2026-12-04, their own docs)

| Job | Baseten | Together | Fireworks | Modal | Anyscale |
|---|---|---|---|---|---|
| Bring a model | Truss `config.yaml`, `baseten model push` | certified configs; fine-tunes of supported architectures; own vLLM container | `firectl model create` from Hugging Face or local | weights on a Volume, `gpu=` per function; Managed Endpoints | Ray Serve LLM on vLLM, `anyscale service deploy` |
| Versions, promotion | environments (staging, production), rolling deploys with pause/resume/cancel, shadow traffic | immutable revisions; rollouts 5/25/50/100% with metric gates; shadow and A/B tests | routers split traffic by replicas; roll back by scaling the old deployment | deployment history, `modal app rollback` | canary percentage, manual and automatic rollback |
| Scale | concurrency target, scale to zero, startup time | replica floor and ceiling, scale to zero | min/max replicas, scale to zero | autoscaler targets, memory snapshots for cold starts | `target_ongoing_requests` |
| Keys, roles | team keys limited to environments; Admin/Member/Viewer | console keys; "You can't cap spend or rate-limit individual API keys"; project roles | keys that expire; four roles | RBAC; environment-scoped proxy tokens | service-account keys; org/cloud/project roles |
| Usage, billing | daily usage per resource; budgets (enforced for Model APIs) | usage by model and key; budgets "planned" | usage by deployment, model, key, tags; spend limits (enterprise) | `modal billing` per app; spend limits stop workloads | cost by project, user, instance; soft budgets |
| Observe | p50-p99 latency, time to first byte, decode tok/s, tensor-core use, memory bandwidth; logs; OpenTelemetry traces | TTFT and latency at edge, router, worker; KV-cache use; Grafana; logs API | Prometheus metrics (TTFT, queue, KV cache); audit logs | TTFT for vLLM/SGLang servers; GPU metrics; Slack alerts on crash loops | requests, latency, errors; Grafana; 30 days of logs; status alerts |
| Performance | TensorRT-LLM engines, speculation (MTP, Eagle, n-gram), FP8/FP4 | speculation per certified config; Megakernel; Together Compiler ("There is no flag to set") | speculation, FP8, an open benchmarking tool, FireOptimizer (draft model) | engine guidance, a vLLM-vs-SGLang almanac | vLLM benchmarking guide, concurrency by hand |
| Steer long work | pause/resume/cancel a rollout; stop a training job | pause/resume a rollout; cancel a batch | scale a deployment; resume a fine-tuning job | stop an app; cancel a call | job priority and preemption; terminate a job |

What none offers (each checked on its own docs, 2026-12-04): a self-serve optimisation run on your model (profile, the
gap to the hardware's limit, kernels generated and gated, a concurrency sweep against a reference engine); the record of
why each optimisation was chosen; per-setting quality gates against a reference engine; an approval step before an
optimisation or a promotion is applied; alerts on latency targets; per-key rate or spend limits (Together says it cannot
cap a key; ours meters per key already).

## The jobs, and the screens for them

### 1. Launch a model
The engineer has a model and hardware and wants it served faster than the reference engine, at the same quality.

**Screen: New run** (`/runs/new`). Model, hardware, reference engine (vLLM by default), budget, timeline, the stages to
run (v0 to v4), the load sweep (1-128 users), the quality gate. A preview of what the run will do and cost before it
starts.
- Exists: `POST /v1/plan`, `POST /v1/preview`, `POST /v1/runs` (arc/api_v1.py), `GET /v1/hardware`.
- Missing: choosing which stages and which sweep loads in the request (today the spec's fields); a per-run quality
  gate choice (today the registry's rule).

### 2. Watch a run
**Screen: Runs** (`/runs`). One line per run: model, hardware, the stage it is at and its answer, time used and left,
spend against budget, who stepped in. Running first.
- Exists: `GET /app/stage-runs`, `GET /v1/runs`, `GET /app/live`, `GET /app/detached`.

**Screen: Run** (`/run/:id`, built). The run's state in one sentence, its decode step against the hardware's limit,
the stages with each answer, what is in flight, communication between GPUs, every stage's findings with sources.
- Exists: `GET /app/runs/{rid}/stages`, `/comm`, `/v2`, `/v3`, `/profiles`, `/parallelism`, `/ledger`.
- Built (lane-u-next): `GET /app/runs/{rid}/agents` (arc/agents_view.py): each agent's lane, lever, state (running,
  done, failed, lost), spend against budget, report, and its last action from the tail of its own stream.

### 3. Intercept a run
On the Run screen, the controls a person needs, each recorded as an intervention with who and why:
- Pause, resume, stop: exists, `POST /v1/runs/{rid}/stop`, `/resume`; pause through steering `POST /runs/{rid}/pause`
  (arc/api_steering.py, operator token).
- Change priority: exists, `POST /v1/runs/{rid}/priority`.
- Extend the timeline or the budget: timeline exists (`POST /runs/{rid}/timeline`); budget is missing.
- An agent's proposal: approve, veto, edit: exists, `GET/POST /runs/{rid}/proposals/{pid}/approve|veto|edit`.
- Nudge with a note, redirect: exists, `POST /runs/{rid}/nudge`, `/redirect`.
- Built on the Run screen (the Steer section): pause and resume, a note to the run's agents, and each proposal waiting
  for review with approve and veto and the time it applies by default; through the run's own steering code
  (`/app/runs/{rid}/steer`, the operator sign-in shared with Deployments).
- Missing: stop, priority and timeline from the Run screen (they exist in `/v1`); budget extension.

### 4. Judge the result
**Screen: Model** (`/models/:slug`, built). The best measured candidate: its throughput against vLLM, quality, cost,
launch verdict; the InferenceX AgentX sweep (throughput per GPU against interactivity, 1-128 users); one load metric by
metric; candidates; our best over time; quality, cost, prices, what the app did, what is live, each in a disclosure.
- Exists: `GET /app/models/{slug}/results`.
- Missing: the reference engine at more than one version (vLLM nightly vs release) for a like-for-like history.

### 5. Ship it
**Screen: Deployments** (`/models/:slug/deployments`, built in lane-u-next). The live endpoint and its versions: which setting and
engine each runs, when it went live, its smoke test; blue/green swap to a candidate and rollback to the previous
version; keys (create, revoke, per-key usage); price (the owner's call, set here and shown on the endpoint).
- Exists as CLI (infra/launcher/launch.py): `release`, `deploy`, `smoke`, `swap`, `mark`, `keys`, `usage`, `price`,
  `price-set`, `verdict`; records in runs/launch-*/ledger/releases.jsonl (read by the Model page today).
- Built (arc/deployments.py): `GET /app/models/{slug}/deployments` (versions with state, current, the rollback target,
  keys by id and name, price, usage per key and day from the gateway's meter, swap and rollback requests with their
  outcome); `POST .../price`, `POST .../keys` (a new key returned once; a name in use refused), `POST .../keys/{id}/revoke`,
  `POST .../swap` (refused unless the launch rule says swappable), `POST .../rollback` (to the version that served
  before). Every write needs the operator token, an owner's name and a reason, and is recorded in the launch line.
  Swap and rollback are requests: the launch line's consumer (lane-launch-endpoint cd76da2e: request_taken, the
  outcome, request_done) builds, deploys, smoke-tests and only then serves.
- Missing: a canary share (job 11), usage in money by key per month (needs the price history).

**Try it** (on the Model screen, built): a chat with the live endpoint through the app; the key stays on the server.
- Exists: `POST /app/models/{slug}/chat`.

### 6. Keep it fast in production
**Screen: Insights** (`/insights`, the dashboard part). Live traffic per model: requests, tokens, TTFT and inter-token
latency percentiles, errors, cache hit rate, cost per million tokens from the bill; alerts when a target is missed;
what the autoresearcher found and is trying on live traffic (the loop continues after launch).
- Exists: the gateway's metering records (one per request: tokens, cached tokens, time to first byte, total time, key),
  `GET /v1/usage` on the endpoint; the live system's windows (runs/live2-*).
- Built (lane-u-next): `GET /app/insights` (arc/insights.py): the gateway meter's last day summed and per hour:
  requests, errors, TTFT and ITL from the gateway's first-token metering (lane-launch-endpoint 57c5d1be), output speed,
  tokens; the screen at `/insights` with the knowledge lane's `GET /app/capacity` beside it.
- Missing: alert rules and their state (`GET/POST /app/alerts`); traffic per model once a second model serves.

### 7. Trust what it says
Every number links to its record; every intervention is listed with who, when and why; every optimisation keeps its
gate verdict and its measured outcome.
- Exists: the ledger with hash-chained records, `GET /app/runs/{rid}/ledger`, the audit (arc/audit.py, run in the
  30-minute loop at zero findings).
- Missing: a per-number "Why" panel (the decision that produced a setting: proposal, gate, measurement) as one route.

### 8. Accounts and roles
An organisation, its members and their roles: admin (keys, price, members), engineer (launch, intercept, swap), viewer
(read). Every intervention says who did it (today: "not recorded" for most, from the ledger's `people` items).
- Exists: the operator token for steering (`X-Arc-Operator-Token`, arc/api_steering.py); interventions recorded per run
  (`people` in `GET /app/runs/{rid}/stages`).
- Missing: the app's own sign-in (today it listens on localhost only); `GET/POST /app/org/members`, roles on every
  write route, the actor on every record a write route makes.

### 9. Notifications
Run events to email, Slack or a webhook, with per-user rules: stage done, gate failed, a proposal awaiting review (with
its review window), launch-ready, a sweep point lost or invalid, a deploy or rollback, spend at 80% and 100% of budget.
- Exists: alerts per run (`GET /v1/runs/{rid}/alerts`; arc/caps.py `alerts_due` for spend; arc/release.py writes deploy
  and rollback alerts).
- Missing: `GET/POST /app/notifications/rules` (event kinds, channel, who), the senders (email, Slack, webhook) and a
  delivery log.

### 10. Capacity
GPUs in use and by what; the queue in order with priorities, how long each has waited and why (a higher class waiting,
the cap, a hold). Under Insights, and a line on Runs.
- Exists: the lease log and its queue (arc/gpu_lease.py `queue`, `explain`, `in_use`, `cap`), `GET /v1/leases`.
- In progress: `GET /app/capacity` (the knowledge lane, Dec 4: the lease log read as in use by run and job, the queue in
  order with each wait and its reason); the Insights screen shows it when the route answers, and says it is not
  available until then.
- Missing: a priority change from the queue (`POST /v1/runs/{rid}/priority` exists per run).

### 11. Safe rollout
Beside blue/green: a canary at a traffic share, promoted after its windows hold, rolled back automatically on a latency,
error or quality regression.
- Exists: arc/release.py (`canary_share`, `canary_step`: "rollback" on a regression, error rate or crash, from the live
  loop's per-window verdicts), the live system's records (canary_started, canary_share, canary_ended, rollback_done,
  current; runs/live2-*), docs/live_loop.md section 5.
- Missing: the launch endpoint's own canary (infra/launcher/launch.py has `swap`, whole traffic at once): a canary share
  on the gateway and its windows; `POST /app/models/{slug}/deployments/{version}/canary` and its state in the
  deployments route.

### 12. API parity
Every action in the app is an API call, documented, for providers who automate: launch, stop, resume, priority,
pause, approve, veto, edit, nudge, swap, rollback, canary, keys, price, notifications, compare.
- Exists: arc/api_v1.py (runs), arc/api_steering.py (steering), arc/app_api.py (reads, chat); the launch CLI.
- Missing: one reference document generated from the routes (OpenAPI from the FastAPI apps, published at `/docs` of
  each, joined), and the Deployments, Capacity, Notifications, Accounts and Compare routes above.

### 13. Compare
Two runs, or two settings of one model, side by side: their sweeps on one InferenceX chart, their quality per check,
their cost, what differs in their configuration and engine.
- Exists: the data for each (`GET /app/models/{slug}/results`: candidates, sweeps; the registry's settings with their
  engine and switches).
- Missing: `GET /app/compare?a=…&b=…` (the two sides, aligned per load and per check, and the configuration diff).

## Build order (the lead, Dec 4)

1. Deployments: versions, swap, rollback, keys, usage, price, with the launch rule's verdicts (the revenue path).
2. The Run screen's agents stream and intercept controls.
3. Insights, with Capacity.
4. New run.
Each screen's APIs go to the train as they are built, with screenshots per screen.

## Navigation

Runs · Models · Deployments · Insights, and the account menu (members, keys, notifications). A run, a model and a
deployment each have their own screen; Compare opens from two selected runs or settings. The older pages (run tabs, stage pages) remain reachable from a run's "full research record" link until
each is rebuilt.

## Copy rules

1. Plain, specific words. Say what happened and what is measured: "19% faster than vLLM at 16 users", not "blazing".
2. Measured words only. A number has a record behind it; a number that is not measured is not shown, and the place says
   "not measured" or "measuring".
3. No filler: no "Welcome", "Great news", "Let's", "seamlessly", "powerful", "magic", "effortless", "AI-powered",
   "cutting-edge", "best-in-class", "unlock", "supercharge".
4. No exclamation marks. No emoji.
5. No jargon in the reading text: no internal ids (setting ids, record numbers, commit hashes, file paths); they are in
   Sources. Name the benchmark ("InferenceX AgentX"), not "the fixed benchmark".
6. A claim says its scope: the load, the hardware, the test ("at 16 users; other user counts not measured yet").
7. Verbs on controls say the action: "Pause", "Resume", "Stop", "Approve", "Veto", "Send note", "Swap to this version",
   "Roll back".
8. Times as people say them ("Dec 4, 4:19 am"); durations with units; numbers grouped (12,623).
9. An error says what failed and what to do, without a stack trace or a key.
10. Labels are nouns a provider uses: Runs, Models, Deployments, Keys, Usage, Price, Insights.

Enforced by page tests where it can be checked: no file path, record number or setting id in the reading text; the
benchmark named; "measuring" only while a load runs; claims scoped to the measured load.
