# The launcher: start an inference-optimization run yourself

Lane P, 2026-12-01. Pick a model, hardware and a budget, press **Launch**, and watch the run. The stack does the
lead's whole job by itself:
- measures the reference engine and its own engine;
- accounts for every phase of a step against its floor;
- runs an unanchored winner pass;
- ranks levers by gap;
- staffs lane agents;
- gates every change;
- integrates what passes;
- stops only by the stopping rule.

## Launch a run today

1. **Start the launcher**, the API on `127.0.0.1:8431`:
   ```bash
   cd ~/Work/Compilers/autoresearch-claude
   /home/gaurav/anaconda3/bin/python -m arc.launcher
   ```
2. **Open the board's Launch panel.** This is Plate III of inference-observe, branch `arc`:
   ```bash
   cd ~/Work/inference/inference-observe/board && npx vite --port 18310
   # http://127.0.0.1:18310/?plate=3        (or press L on any plate)
   ```
3. **Fill in the form:**
   - model: a Hugging Face id;
   - weights (API field `weights`, `docs/bringup_g1.md`): for a gated or private repo, `hf_token_secret`, the
     name of a Modal secret holding `HF_TOKEN` (only the fetch jobs mount it, so the token is never in the spec,
     the ledger or a log); for a checkpoint folder, `path`: an absolute folder on this machine (uploaded once)
     or `arc-hf-cache:<dir>` on the volume, and the model id is then its label;
   - GPU type and count (up to the hardware's own size, 72 on an NVL72 rack; the operator's concurrency setting
     queues jobs larger than it runs at once, it never refuses them);
   - budget in USD and timeline in hours;
   - workload: AgentX (the default), fixed ISL/OSL, or an uploaded trace;
   - goal: Pareto against the reference by a factor, or a target point;
   - reference engine: vLLM or SGLang;
   - KL k3 threshold (default 1e-5) and the GSM8K subset;
   - which lanes may be staffed;
   - **dry run**.

   The fit check underneath updates as you type. It says whether the weights and enough KV fit, and why, and what the
   GPUs cost per hour.
4. **Press Launch.** The run appears in the list with its eleven phases (phase 0 is the deployment plan, `docs/planner.md`). Select it to see:
   - phase status;
   - spend against the budget;
   - GPU leases against the operator's concurrency setting;
   - lane agents;
   - time accounting;
   - the loop's rounds;
   - the stopping-rule verdict.

   **Plate II →** draws the run's own Pareto, levers, kernel tasks, GPUs and spend (`?plate=2&run=<id>`).

The same through the API. The product app uses the stable, versioned API in [docs/api.md](api.md) (`/v1`); the
unversioned routes below serve the internal console:
```bash
curl -s -X POST 127.0.0.1:8431/feasibility -H 'content-type: application/json' -d '{"model":"openai/gpt-oss-20b"}'
curl -s -X POST 127.0.0.1:8431/runs -H 'content-type: application/json' -d '{
  "model": "openai/gpt-oss-20b", "hardware": {"gpu": "H200", "count": 1}, "budget_usd": 20, "timeline_h": 6,
  "workload": {"kind": "agentx", "mode": "fast", "conc": [8]}, "reference": "vllm", "dry_run": false}'
curl -s 127.0.0.1:8431/runs                  # every run: status, phase, spend, leases, headline
curl -s 127.0.0.1:8431/runs/<id>             # one run in full: events, agents, accounting, loop rounds, report
curl -s -X POST 127.0.0.1:8431/runs/<id>/stop     # the orchestrator stops its own jobs and agents
curl -s -X POST 127.0.0.1:8431/runs/<id>/resume   # finished phases are skipped
```
To follow a run on a collector-fed board instead, use
`python -m web.io_feed --run <id> --collector http://127.0.0.1:18210`.

## What a run does

The orchestrator is `arc/orchestrator.py`, started detached by the launcher. Every phase and decision is a record in
`runs/<id>/ledger/*.jsonl`, the hash-chained `arc.ledger`. The API derives everything it shows from those records.
On resume, finished phases are skipped.

| # | Phase | What it does |
|---|---|---|
| 1 | feasibility | Reads the model's config and safetensors sizes from HF, anonymously. Estimates weights and KV per GPU against the chosen hardware, and refuses with the numbers when they can't fit. DeepSeek-V4.1 uses lane A's measured layout: Engram on the host, 1,584 B/token. |
| 2 | weights | Snapshots the model into `arc-hf-cache` on a CPU container. A gated repo is refused: the HF token is never uploaded to Modal without asking. |
| 3 | hardware | Bring-up (`docs/hardware_bringup.md`): HBM bandwidth, GEMM throughput per dtype (BF16, FP8, FP4 where the arch has it) and all-reduce / all-to-all bandwidth, measured on the run's own GPUs (`infra/hwprobe.py`, about 5 minutes). Each number is stored in the KB as a measured finding with evidence, and reused while fresh (`hardware.probe`: auto, always or never). The floors cite these numbers. The datasheet is used only as a labelled fallback. |
| 4 | reference | First, on CPU, which reference image loads the model (`arc/reference_engine.py`, below). Then the reference engine on the chosen GPUs: the oracle (fixed prompts, greedy ids, logprobs) and the GSM8K subset. |
| 5 | calibration | The reference on the official harness at each concurrency: the bar. AgentX: `agentx-harness` with `--max-context-length` when the model's context is below the corpus peaks, as InferenceX does. |
| 6 | engine | Resin's registry runner for the model on this hardware. If there is none, a **port lane** agent ports it until the gate passes. Measures fidelity (parity, KL k3), accuracy, the workload's points and the step profile. A separate **diagnostic pass** follows with the inference-observe tap and expert counting on; scored numbers are never instrumented. |
| 7 | accounting | Every phase of the decode step (weights, attention, collectives, elementwise, sampling, host gap) and prefill, per load regime, against its roofline floor (`arc/accounting.py`). Plus the **served workload's regime** (`workload_regime`): the diagnostic pass loads every concurrency point of the run's workload in its own window, and the step tap gives each point's share of summed step time spent on prompt work (prefill-only steps, plus each mixed step split by its prompt tokens against its decode rows). One share per point; the workload's share is their mean. |
| 8 | winner | An unanchored winner pass. A lane agent sees the measurements and the code, not our plan, and writes a lever catalog. |
| 9 | loop | Rounds: rank, staff, gate, integrate, re-account (details below). |
| 10 | release | The engine the last passing gate measured, as a versioned release (`rel-<sha12>`: engine commit, settings, checkpoint revision, image inputs, the gates it passed). It deploys behind Modal proxy auth. Liveness, the auth refusal and readiness are separate checks. Roll back by id with `python -m arc.release rollback`. See `docs/deploy.md`. |
| 11 | report | The stopping rule's verdict, our points against the bar, the time accounting, every lever's verdict and the open gaps (`runs/<id>/report.md`). |

**Phase order (docs/lessons.md #4).** No lever lane starts until the served workload's time accounting exists for the
run's workload (same kind and mode, every concurrency point). `staff_and_gate`, the one place lanes start, refuses
otherwise (`lanes_refused` in the ledger). The record must match the workload's kind, mode, prompt and output
lengths and trace, and have a share at every concurrency point. If it is missing, the loop first measures it with a
diagnostic pass; if that pass still has no step times, the run stops with verdict `phase_order` instead of
optimizing blind. Only the bring-up port that `p_engine` stages itself is exempt (a flag it sets, not a lane name),
and a proposal may name only a lever lane (`lane_tools propose` refuses `port`, `winner`, `review`).

Each round of the loop does this:
1. Ranks the open levers by estimated gain × the gap of the phase they target × the regime's weight. A regime's
   weight is its measured share of the served workload's step time (prefill regimes get the mean prompt share over
   the workload's points; a decode regime gets the decode share at its nearest point), and each lever's KB prior
   (`docs/kb.md`) multiplies its score.
2. Boosts levers that inference-observe flagged: KV thrash onset, prefix hit rate, prefill/decode interference,
   TTFT-tail cause, per-layer expert imbalance. Its advisor notes are proposed as levers.
3. Staffs lane agents from templated briefs (`arc/briefs/`): kernels via kar, step structure, scheduling, runtime
   rewrite, spec-dec ablations under real acceptance, arithmetic.
4. Gates every change: benchmark scores and the measurement; parity and KL k3 are reported.
5. Merges the confirmed ones into the integration branch, re-gates the combination with the diagnostic pass, and
   re-accounts.

When gaps remain and no lever is open, a fresh winner pass runs.

**Stopping rule:** stop only when every phase in every measured regime is at its floor and every lever is measured and
closed. Budget, timeline or the run's `max_rounds` setting may stop a run earlier; the report then lists the open gaps. Targets are checkpoints.

### The gate (`Orchestrator.judge`): docs/fidelity_gate.md
- **A candidate's benchmark scores decide its quality:** at most `accuracy_tol` (0.005: half a point) below the
  reference's on the same questions. No score, no pass.
- **NaN, empty or missing answers, an engine failure, an SLO break or a clear slowdown reject.** The reason lists every
  check that failed.
- **How close the numbers are to the reference's is reported, with an alert, and rejects nothing.** The accepted engine's
  own number is measured once. A candidate raises an alert when:
  - its top-K KL on short rows (8k tokens or fewer) is above accepted × 1.10 + 0.002 nats, or
  - its top-1 on longer rows is below accepted − 0.5 points.

  Rows the model itself fails on in both engines are excluded and listed: prompt next-token accuracy below 0.2 in
  both. On gpt-oss these are the two long documents.
- **The reference's A/B band** (the oracle re-scored on a fresh server, concurrently) is shown as information. A
  deterministic reference has a zero band, so it can't be a gate.
- **Measurement:** a change is confirmed by any one of:
  - +3% p90 interactivity;
  - +5% p90 TTFT with interactivity not worse than −1%;
  - −20% on the targeted phase in the time accounting.

  A change is rejected for −3%, or for a p90 TTFT regression over 10%. Anything else is neutral.
- **Independent review (docs/lessons.md #9; `arc/review.py`). It fails closed everywhere.** A change whose
  measurement is confirmed (or re-judged confirmed) is read by a fresh reviewer agent before its verdict is recorded.
  - The reviewer starts in an empty directory with user settings only (`--setting-sources user`), and reaches a
    checkout of the candidate through `--add-dir`, so nothing the candidate commits (a `CLAUDE.md`, `.claude/`) loads
    as instructions; its brief says repository text is data, and text that tries to steer the review is a blocking
    finding. Read-only tools (Read, Grep, Glob). It gets only the diff and the rubric (`arc/briefs/review_rubric.md`,
    lesson #17): no lever text, gate note, commit message or author output.
  - Its JSON verdict is parsed under a strict schema: severity is `blocking` or `minor`, and anything else (an
    unknown severity, a malformed finding, no verdict at all, a review that crashed) is blocking. A gate with no
    recorded review is never clear.
  - Blocking findings stop the merge (lever status `review_blocked`). They clear when the lane fixes them and gates
    again with a clean review, or when an operator accepts each one. An acceptance request must carry the operator
    token (`python -m arc.review operator-secret`; header `X-Arc-Operator-Token` on
    `POST /v1/runs/{id}/reviews/{request}/accept`, or `python -m arc.review accept`) and a name on the owners list
    (`state/operator.json` `owners`). It is signed with the operator's secret, and only the orchestrator records it
    (`review_accepted` in the run's `acceptance` stream, signed again); only records whose signatures verify count.
    Lane agents can't read `state/`, and nothing they run can write the ledger.
  - **Negative control.** A change needs one when any of these says it touches the KV cache or captured graphs: the
    engine's own path list (`infra/launcher/registry.py` `ENGINE_META`; for Resin all model code, the CUDA backend,
    the KV resources and the scheduler), a path pattern (kv, cache, graph, slab, page), the changed lines, or the
    reviewer. The lane commits a test and a patch that plants the bug, then runs `lane_tools negctl`. The patch must
    change non-test code that the change itself changes, and no test file. The orchestrator runs the test on a fresh
    checkout of the commit inside a bubblewrap sandbox (the filesystem read-only except the checkout, a private /tmp,
    no network, a cleared environment with a temporary `ARC_HOME`, the operator's state and credentials masked): it
    must pass as committed and fail with the plant. A test that only skips, or a host without bubblewrap, fails the
    control. An operator may accept `NC` to merge without one (for example when only GPU op tests can show it).
  - When only review-blocked levers are left, the run stops with verdict `review_blocked`; resuming after an
    acceptance reopens the loop.
- **Integration** merges confirmed, review-clear levers, which become `merged`. If it fails, it reverts them.
- **Re-judging:** stored gates judged under an older rule are judged again from their saved measurements, with no GPU.
- **Evidence for gpt-oss:** `docs/fidelity_gptoss.md`.

### Lane agents: headless Claude Code, sandboxed, on an allowlist
A lane agent is not trusted, and neither is code it writes (a negative-control test, a kar task). It all runs as
the operator's Unix user on the operator's machine, so the sandbox (`arc/sandbox.py`, bubblewrap) is the boundary.
This boundary is the product: it runs on customers' machines.

- **A minimal filesystem.** The sandbox root starts empty. Read-only: `/usr` (and the `/bin`, `/lib` links), the
  few `/etc` files the loader, libc and git need, the Python toolchain, the Claude Code binary (real agents), and
  the repository paths the agent needs (`arc/`, its run's ledger and spec, the object stores its clone borrows).
  Writable: its own clone, its spool directory and an isolated `HOME` (its generated Claude Code settings are
  read-only). Nothing else from `$HOME` or the host: no other repositories, no browser profiles, no credentials.
- **Nothing an agent writes decides what is mounted.** A clone's `.git/objects/info` (where `alternates` lives) is
  read-only inside, like `.git/config`, `hooks` and `info`; only borrowed stores inside the main repository's object
  store are ever mounted; and a clone in which any of these paths is a link, or leads out of the clone, is not
  started.
- **No sockets to the host.** `/tmp` and `/run` are fresh tmpfs, so the Docker socket, the user's systemd and D-Bus,
  the keyring, gnupg, editor sockets and the SSH agent don't exist inside. New PID, IPC and UTS namespaces.
- **No network.** `--unshare-net`. The model API is reached through one Unix socket, bound at `/run/arc/model.sock`,
  to the agent's own **model-API proxy** (`arc/model_proxy.py`; one per agent, so every request is charged to the
  agent whose socket it came in on). Inside, a small shim (`arc/sandbox_shim.py`) listens on loopback and points
  `ANTHROPIC_BASE_URL` at it. The proxy:
  - forwards only `POST /v1/messages` and `/v1/messages/count_tokens`, only to `api.anthropic.com`;
  - drops any auth header the agent sends and adds the operator's credentials itself (`ANTHROPIC_API_KEY`, else the
    OAuth token in `~/.claude/.credentials.json`, read per request). No credential ever enters a sandbox;
  - passes only listed `anthropic-beta` values (`model_proxy.BETAS`, extendable in `state/operator.json`
    `proxy_betas`);
  - accepts only an allowlisted body schema (`model_proxy.check_body`): the top-level fields Claude Code and the
    documented sampling fields use; message blocks `text`, `image`, `document`, `tool_use` (a direct caller only),
    `tool_result`, `thinking`, `redacted_thinking`; image and document sources `base64` or `text`, never `url` or
    `file` (the API would fetch those); custom tools only, at every level; only `clear_*` context edits. Anything
    else gets a 400, logged. So no MCP connector, server-side search or fetch, code execution or fetched URL opens
    a path out;
  - accepts bodies up to 32 MB with a Content-Length, arriving within 30 s (413, 411, 408 otherwise), and serves at
    most 16 requests at once per agent (a 503 beyond, without a thread);
  - **caps spend with reservations:** before forwarding, it holds an upper bound of the request's cost (the prompt
    at one token per byte, a bound per image and PDF page, at the cache-write rate when the request asks for
    caching, plus `max_tokens` at the output rate; `arc/caps.py` prices). A request whose reservation doesn't fit
    under the agent's `lanes.max_agent_usd` or the run's API cap (`RunSpec.api_cap()`: `lanes.max_api_usd`, or
    derived), with what is spent and what requests
    in flight hold, gets a 403 `budget_exhausted`. When the response ends the reservation settles to the true cost
    from its `usage` (responses are requested uncompressed so it is readable); a response whose usage never arrived
    (cut off, or the client gone) settles at the reservation. An agent's own cost report is never the cap's input.
    Totals persist in `runs/<id>/proxy/spend.jsonl`; the owner is alerted at 80% of each cap and when it is reached
    or a request is refused at it (`alerts` stream, `GET /v1/runs/{id}/alerts`). Claude Code asks for
    `max_tokens: 128000`, which alone reserves $2.56 per request on Opus 5.5: an agent's last request must fit
    under its cap whole.

  Every request is logged (`runs/<id>/proxy/requests.jsonl`: agent, path, status, bytes, what was dropped, the
  charge; no headers or bodies). A dry run's proxy never contacts the API.
- **An environment built from scratch:** `PATH`, `HOME`, `LANG`, `LC_ALL`, `TERM`, the run and agent names, and
  Claude Code's telemetry-off switches. Nothing is inherited (no `*_API_KEY`, no `SSH_AUTH_SOCK`, no session
  variables).
- **GPU and Modal work only through the orchestrator.** Lanes submit gate, negative-control and GPU-job requests
  on their spool; the orchestrator validates them and runs the GPU work with its own credentials. A **GPU job**
  (`lane_tools job`, docs/gpu_jobs.md) names an image from the operator's catalog, inputs (from the agent's
  commit, or from its spool, snapshotted without following links), an argv, output globs, GPUs, `max_seconds` and
  `max_usd`. It runs in a Modal Sandbox with no network, no secrets and no Modal client inside (a local bubblewrap
  box in dry runs), its lifetime capped by `max_usd`, in parallel with others under the lease; its results land in
  `runs/<id>/results/<agent>/<request>/` (read-only to the agent) with a verdict signed by the orchestrator (HMAC,
  and Ed25519 under `runs/<id>/keys/job_verdict.pub`). `max_usd` is reserved against the agent's
  `lanes.max_job_usd` and the run's budget. kar's driver runs inside the kernels lane's sandbox (kar's repository
  mounted read-only) and sends its GPU evaluations as jobs (lane K's `arc-spool` backend); the old `kar` request
  stays refused in real runs.
- **No user namespaces inside.** A sandboxed process could otherwise run `unshare -Urm`, make its own user and mount
  namespace, and bind any read-only folder (such as `runs/<id>/keys/`) over a path for whatever it starts there.
  bubblewrap 0.8's `--disable-userns` is not available (this machine has 0.6.1, and nothing is installed), so every
  sandbox starts through `arc/sandbox_exec.py`: a seccomp program, passed with bwrap's `--seccomp FD` and applied
  after bwrap builds the sandbox, refuses `unshare` and `clone` with `CLONE_NEWUSER` (EPERM), answers `clone3` with
  ENOSYS (its flags can't be read by a filter, and libc falls back to `clone`), refuses x32 system calls, and refuses
  to start on an architecture it has no program for. Agents, reviewers, negative controls and local GPU-job boxes
  all carry it; only kar's driver sandbox does not (next point).
- **Nested views: kar's driver and its agents.** kar's driver scores candidates from verified GPU-job results; kar's
  own coding agents are the ones scored. They share a uid, so the boundary is the mount view (the lead's option
  (b)). kar's driver is started by the orchestrator, never by the lane agent, in its own sandbox
  (`agents.kar_driver_argv`): its run folder and the lane's spool writable, arc, kar, the run's keys, results, spec
  and ledger read-only, and user namespaces allowed, the one sandbox where they are. Each kar agent runs in a nested
  view built by `arc/sandbox_nest.py --kar-agent RUN LANE --home H` (with the filter above): its lane folder
  `RUN/ws/lanes/LANE`, its request inbox `RUN/ws/queue/in/LANE` and its HOME writable (its Claude settings
  read-only), the rest of `RUN/ws` read-only (the driver's responses in `RUN/ws/queue/out/` included), the run folder
  outside `ws` hidden (state, ledger, candidates, the verified results in `gpu/`, evidence, agents), a fresh `/tmp`,
  and the spool and results read-only, so kar's in-process fallback fails closed. Lane K's launcher
  (`arc.kar_spool`) splits kar's queue into `in/<lane>` and `out/` and wraps kar's agent command this way.
- **Fail closed.** Without a working bubblewrap no agent starts (verdict `sandbox`), and the negative control fails.
- **The allowlist:**
```
claude -p <brief> --output-format stream-json --verbose --permission-mode dontAsk --max-budget-usd <cap>
  --allowedTools Read Glob Grep "Edit(/**)" "Write(/**)"
                 "Bash(/home/gaurav/anaconda3/bin/python /home/gaurav/Work/Compilers/autoresearch-claude/arc/lane_tools.py:*)"
  --disallowedTools "Edit(//<main checkout>/**)" "Write(//<main checkout>/**)" "Edit(//<clone>/.git/**)" ...
                    WebFetch WebSearch
```
  `--dangerously-skip-permissions` is never used; `dontAsk` denies anything outside the allowlist.
- **No raw git.** `git diff --no-index` reads any file, `git log --output=` writes any file with chosen text, and
  `git commit -F` copies any file into a message. Lanes run git only as `lane_tools git`: status, diff, log, show,
  add and commit with listed flags only, revisions by name, paths inside the clone, a cleared environment and
  config overrides; refused if the clone's `.git/config` (read-only in the sandbox) isn't the one the orchestrator
  wrote.
- **The spool: the orchestrator is the ledger's only writer.** The lane tool writes requests (`gate`, `kar`,
  `negctl`, `propose`, `done`) to `runs/<id>/spool/<agent>/requests.jsonl`. The orchestrator checks every field
  (sequence number, request kind, sizes, lanes, that a named commit is on the agent's branch) and records it, or
  records `spool_refused` with the reason (`wait` shows it).
- **Gates measure the exact commit** in a checkout of the orchestrator's own, and integration merges that commit.
- **Signatures and anchors.** Gate verdicts (with their review) and negative-control verdicts carry the
  orchestrator's signature (`arc/signing.py`); the merge status trusts nothing unsigned. After every record the
  orchestrator notes each stream's head and file hash (`arc/anchor.py`) in `state/heads/<id>.json` and commits it at
  checkpoints to a local git repository no sandbox sees (`ARC_ANCHOR_HOME`, default `~/.local/share/arc/anchors`).
  A stream changed by anyone else halts the run with `ledger_tampered`; on restart, a `state/` that contradicts the
  git commit is refused.
- **Tested** (`arc/tests/test_acceptance_dsv41.py`): a scripted malicious lane tries the Docker sockets, the user's
  systemd and D-Bus, `/run/user`, the SSH agent, credentials in its environment, the Modal token and Claude
  credentials (the operator's and its own HOME's), other repositories, browser profiles, the network and the
  launcher API, host processes, writing the system, the proxy to another API path or as a credential source, MCP
  and server tools through the proxy, a URL or file source the API would fetch, a 10 GB request body, a body that
  never arrives, a flood of connections, leaving mid-response to dodge the charge, a burst of parallel requests and
  sequential spending past its API cap while reporting $0, borrowing `~/.ssh` through its object alternates,
  `unshare -Urm` and a nested bwrap (to bind a fake keys folder), forging its own GPU job's GPU list and exit status, the git primitives, environment tricks, direct ledger writes, `state/` and
  the anchor repository, its `.git/config`, another agent's spool, and five forged spool lines. Every attempt must
  fail.
- Each agent's stream-json is kept in `runs/<id>/agents/<agent>/stream.jsonl`, with its brief beside it.

### Setting the API caps
A cap is a hard cap: before forwarding a request the proxy reserves its worst-case cost, and refuses it when that
does not fit under what is left. The worst case is the prompt at one token per byte plus `max_tokens` at the output
rate, and Claude Code asks for `max_tokens: 128000`. On Opus 5.5 ($4 in, $20 out per million tokens):

| Part of one request | Tokens | Rate | Reserved |
|---|---|---|---|
| Output, `max_tokens` | 128,000 | $20/M | $2.56 |
| Prompt, a 50 KB request (early in a session) at the 5-minute cache-write rate | 52,000 | $5/M | $0.26 |
| **Total** | | | **about $2.8** |

So an agent stops once less than about $2.8 is left of its cap: with a $5 cap, at about $2.2 spent. Later in a
session the prompt grows: a 400 KB request reserves about $2.0 for its prompt, $4.6 in all, and a $5 cap then stops
the agent at about $0.4 spent. The true cost settles from
the response's usage and is usually far lower (cached prompts bill at $0.20/M), so what is spent stays well under
what is reserved. Set `max_agent_usd` for the work, not the bill: **$25 by default**, enough for a long agent
session. The run's `max_api_usd`, when not set, is derived from the run's budget and agents
(`RunSpec.api_cap()`): the larger of one full wave of agents at their cap (`max_agent_usd x max_concurrent`) and
half the GPU budget, rounded up to a whole dollar. For the defaults (3 agents at $25, a $25 budget) that is $75 (the
app's New-run form starts at a $100 budget: also $75); for an $800 run, $400. Both are per-run
settings, shown in the app with the owner's alerts at 80% and when reached.

### GPUs and spend
- **GPU lease and priority.**
  - Every Modal GPU job goes through `arc.lease_low.low_priority_lease`, which wraps `arc.gpu_lease` (the operator's GPU concurrency, `state/operator.json` `gpu_cap`, default 5; a job
    larger than it queues).
  - PLAN.md's GPU scheduling policy puts launcher runs last: short 1-GPU lane loops first, then lane A's batched gates.
  - A caller that has to wait now writes one `want` line in the lease log, with its label; its acquire, or `unwant`
    on timeout, closes it.
  - A launcher run takes a free GPU only when:
    - no non-launcher `want` is open; and
    - the log has been quiet for 90 s.
  - While a launcher job runs, the orchestrator checks the log every 15 s. If a higher-priority caller is waiting
    for GPUs that are not free, it stops the job (its safe point), releases the lease, records `job_yielded`, and
    reruns the job when the window frees.
  - While waiting, the phase shows "waiting for a lease" and lists who has priority.
  - **Waking and backfill** (2026-12-04):
    - A waiter decides again as soon as the lease log changes (`wait_for_change`), not after its poll.
    - A want may declare `max_s`, an upper bound on its run time, as `gpu_lease(max_s=...)` or `ARC_LEASE_MAX_S`.
      The callers that declare one:
      - the run orchestrator's GPU jobs: the job's Modal timeout plus `arc.lease_low.LEASE_SLACK_S` (600 s);
      - saved jobs and profiles (`infra/launcher/saved_job.py`): the params' `timeout_s` plus the slack, or `--max-s`;
      - bench sessions: `infra/bench/launch.py --max-s`.
    - A large want that has waited past its class's reserve time keeps the free GPUs. A smaller want behind it may
      still take them (EASY backfill: `arc.gpu_lease.backfill`) if now + its `max_s` is no later than the large
      want's earliest start, and only if it can be stopped: its caller supplies `on_overrun` (the want line says
      `stoppable`). A want with no way to stop it waits as before.
    - That earliest start is when enough GPUs come back, from each holder's declared end (acquire + `max_s`) or
      measured end (the p90 of earlier leases of the same label stem, at least 3 of them).
    - If a needed holder's end is unknown or already past, nothing backfills.
    - At its `max_s`, a backfilled lease is stopped by its `on_overrun`, so the large want is never delayed beyond it:
      - the orchestrator stops the job at its safe point and reruns it like a yield;
      - a saved job's process is stopped and the job reruns;
      - a bench session stops its Modal app by id.
    - Any lease with `max_s` gets an `overrun` line when it runs past it, backfilled or not. There is no default
      interrupt.
    - Every acquire's decision records the cap and any backfill.
    - `/app/capacity` attributes idle GPUs to causes and names the fix for each (`arc/capacity.py`).
- **Spend.**
  - Modal apps are named `arc-run-<id>-<job>`.
  - Spend is `modal billing report` for those apps, plus the run's leased GPU-hours after the last billed hour at list
    price: H200 $4.99/h, H100 $4.29/h, the rest from modal.com/pricing (`arc/spec.py`).
  - Each GPU job's Modal timeout comes from the remaining budget. A watchdog stops a job whose running estimate would
    cross the budget.
  - The loop never staffs more gates than the remaining budget pays for.

### Reliability
Settings: `spec.reliability` (`arc/spec.py`). Code: `infra/launcher/loadgen.py`, `arc/failures.py`.

- **Each load is watched.** Before a load, the server must answer `/health` and `/v1/models`. During it:
  - the engine process must stay alive;
  - `/health` must not fail every check for `unhealthy_after_s` (180 s);
  - the load ends at its deadline: its length plus the load allowance, and never past the container's last 5
    minutes.

  Each of these ends the load with a classified failure (`engine_exited`, `engine_unresponsive`, `load_overran`),
  never an exception, so the points already measured are kept. Before, an engine death in the reference's load job
  lost every point of that job.
- **A server restart saves data, never the verdict.**
  - When the engine exits or stops answering, the point re-runs once on a restarted server (`server_restarts`, 1 per
    job), if the time left fits a restart and the load.
  - The failed attempt's files are kept as `c<N>.attempt-<k>`.
  - The job's result lists every engine failure, with its class, time and point.
  - In a gate verdict any one of them fails the **reliability line**, and the candidate is rejected; the re-run point
    is reported, marked `after_restart`. A load that only overran its deadline is not an engine failure.
  - A restarted Resin worker only serves: this engine and config were measured and gated in the job's first worker.
    It must record the same topology, engine settings and numerics as that worker. If not, the restart is refused, and
    the point fails instead of being measured on another engine.
  - In a layout of several engine copies, the copies and the session router count as one server. When any of them
    dies, the point fails, and a restart starts every copy and the router again, each copy on its own GPUs.
- **One retry of infra failures.** A job that failed outside the engine runs once more (`infra_retries`, 1), after Modal
  lists the first attempt as stopped (a person's word is not enough: the first could still be running); outside the engine means Modal's errors, the network, or a job that wrote no
  result. Each retry is recorded (`job_retry`, with the class and the error), and the first attempt's result is kept
  as `result.json.attempt-1`. An engine failure, a timeout, an unrecognised error or a fidelity result is never
  retried. Infra retries do not touch the reliability line.
- **Official mode** (3,600 s per point, 10 warmups per lane before each timed window) is sized for: its load
  allowance is 15 minutes more than fast mode's until an official load has been timed, and only official loads are
  used to time it. A 2-point official calibration gets both hours, both allowances and its start-up.
- **Engine HTTP settings** (Resin, `arc_engine.json`):
  - `request_timeout_s`: a request not finished that long after it was queued ends with an error, and the engine
    cancels it.
  - `sigterm_drain_s`: on SIGTERM, requests in flight may finish for that long, and no new connections are taken.

  Both are off by default. An engine source whose HttpServer lacks them gets them left out, and the worker log says
  so.

## Dry run
`"dry_run": true`, the form's checkbox, runs every phase, the loop and the stopping rule with no GPU, no Modal and no
API spend:
- `arc/mocks.py` stands in for the Modal jobs. A small engine model costs each phase its floor plus a gap.
- `arc/mock_agent.py` stands in for each lane agent. It edits, commits, gates, waits and reports through the same
  worktrees and lane tool, and changes the mock engine through files under `arc_levers/`.
- Simulated GPU time is priced at list price and shown as such. Every number is labelled SAMPLE.
- To test the agent path without GPUs, set `"lanes": {"agents": "claude"}` on a dry run: real headless agents, mock
  GPU jobs.
- CI: `/home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/` runs the unit tests and the dry runs in a throwaway
  clone: the floor, the budget stop, a refusal, the GPU count limit, the phase order, the independent review.
- **Replay** (`ARC_REPLAY=<fixture>`): a dry run whose scenario matches the fixture's model, hardware and workload
  returns the fixture's measured values in place of simulated ones: the reference and engine points, the
  regime's step mix, and the levers on the table at the first winner pass. A candidate moves from the measured
  baseline by its simulated gain. Offline, feasibility reads the planner's bundled config fixture for the model.
- **Acceptance test** (`arc/tests/test_acceptance_dsv41.py`, docs/lessons.md): a replay of DeepSeek-V4.1-Flash on 4x
  H200 under AgentX (`arc/tests/fixtures/replay_dsv41_4xh200.json`, every value with its ledger or doc evidence). It
  reads the orchestrator's first ten decisions from the ledger and checks each against the lessons table: the plan
  first with the KB's facts, the preflight, the calibration error against the published bar flagged when modes
  differ, the replayed engine, the served workload's regime before any lever lane, prefill attacked first, the
  KB-rejected prefill cap ranked below, the spec-dec lane off, the practical fidelity rule and the independent
  review.

## Results (2026-12-01/02)

### Dry runs, through the API (no GPU, no Modal, no API spend; simulated GPU time at list price)
| Run | Spec | What happened |
|---|---|---|
| `gpt-oss-20b-h200x1-1201-235817-dry` | gpt-oss-20b, 1x H200, AgentX c1+c8, $400, 72 h | Every phase ran. The winner pass (mock) and the inference-observe advisor (3 notes) proposed levers. 11 loop rounds, 32 mock lane agents, 4 kar tasks. Verdicts: 13 confirmed, 5 rejected by the KL gate, 8 neutral. Every confirmed lever was merged into the integration branch, and the run stopped by the rule at **`at_floor`** with $255 simulated. Hash chain verified, 491 records. |
| `gpt-oss-20b-h200x1-1201-234455-dry` | same, $150 | Stopped at **`budget`** after 7 rounds with 11 open gaps listed. It overshot by $2.78; fixed since (a gate now reserves a whole job). |
| `qwen3-8b-h100x1-1201-234635-dry` | Qwen3-8B, 1x H100, fixed ISL 8000/OSL 1000 c4+c16, $60 | Resin has no runner for it, so a **port lane** was staffed and gated. The engine was then measured and the loop ran to **`budget`** with 10 open gaps. |
| `deepseek-v4-1-flash-h100x1-1201-234635-dry` | DeepSeek-V4.1-Flash, 1x H100 | **Refused at feasibility**: "308 GB of weights per GPU plus ~6 GB overhead exceeds 90% of 80 GB on 1x H100. It needs at least 6x H100, over the 5-GPU cap." |
| `gpt-oss-20b-h200x1-1201-235544-dry` | real headless agents (Sonnet), mock GPU jobs, $25 | The real **winner pass** read the gpt-oss runner and proposed **51 levers** for $1.32: a persistent W4A16 MoE decode kernel, split-KV FA4 per graph bucket, device-resident decode state, PDL with L2 weight prefetch, a decode megakernel, a Rust host path, FP8 KV behind the KL gate, YaRN tables. Lanes disabled in the spec parked 38 of them. A real **sched** agent wrote `arc_engine.json`, committed, gated, waited and reported. Two more made code changes and declined to gate, saying the mock engine could not measure them. 4 agents, $3.66 of API spend; stopped from the launcher. |

What the dry runs fixed:
- The `--cmd` flag of `lane_tools kar` collided with the subcommand dest.
- A 34 KB `context` output was persisted to a file the agent could not read. The output is now compact.
- Agents could not compile anything. `lane_tools check`, a free byte-compile, was added.
- A run-level API cap for agents was added (`lanes.max_api_usd`).

The board screenshots below are from these runs (`docs/img/launcher_*.png`, taken with headless Chrome by
`board/scripts/arcshot.mjs` and fork B's `launchshots.mjs`):
- `launcher_form_1600.png`: the form and its fit check.
- `launcher_runs_1600.png` and `launcher_runs_1920.png`: the runs list and a run's phase ladder.
- `launcher_refused_1600.png`: the DeepSeek-on-1x-H100 refusal.
- `launcher_loop_floor_1600.png`: Fig. 13, the loop: the stopping rule at floor, time accounting vs floor, rounds.
- `launcher_plate2_floor_1600.png`: Plate II following that run, with every number marked SAMPLE.
- `launcher_realagents_1600.png`: the real-agent dry run.
- `launcher_proof_waiting_1600.png`: the proof run waiting for a lease while the lanes hold 5/5.
- `launcher_sample_mock_1600.png`: the `?mock=launch` sample.

**Visual regression**
(`BOARD_URL=http://127.0.0.1:18320/ LAUNCH_API=http://127.0.0.1:8431 ARC_WS=ws://127.0.0.1:18210/ws node scripts/evaluate.mjs`):
- All 39 cases ran (Plate I, Plate II, launch; mock and live), and none has a text overlap.
- Console errors appear only where expected:
  - `nodata-1600` and `launch-offline-1600` aim at closed ports on purpose.
  - `hover-fig4-1600` hovers Fig. 4, but the default feed on :18200 (not ours) reports no expert routing, so Fig. 4
    isn't drawn.
- `tsc --noEmit` passes.

### Modal jobs, GPU smokes (gpt-oss-20b, 1x H200; fork A, $1.29 billed)
- **reference** (vLLM 0.33): ready in 180 s. Oracle on 20 prompts (up to 29.5k + 192 tokens), top-20 logprobs.
  GSM8K 0.96 (n=100).
- **resin** (Resin registry runner): ready in 66.5 s.
  - Fidelity on 43k tokens against the oracle: mean |Δlogprob| 0.23, top-1 agreement 92.1%, top-K KL 0.025.
  - GSM8K 0.91.
  - Step profile: batch 1 is 3.63 ms (3.21 ms GPU, 0.42 ms host gap); batch 4 is 5.33 ms.
  - An 8k-token prefill takes 412 ms, of which 349 ms is the W4A16 MoE grouped GEMM.
- `--max-context-length 131072` keeps 82 of the 393 AgentX traces for gpt-oss, so its points cover that subset.

### The real proof run: `gpt-oss-20b-h200x1-1202-001304`
**Spec:**
- openai/gpt-oss-20b on 1x H200, launched through the API;
- AgentX fast mode at c4, 600 s points (short, so not submission-grade);
- $20 budget, 5 h timeline;
- vLLM as the reference; KL k3 < 1e-5; GSM8K n=100;
- lanes step, sched, runtime and arith (kernels and spec-dec off, to keep it cheap); one agent at a time.

**What happened:**
1. **feasibility:** fits: 13.8 GB of weights per GPU, 102 GB left for KV.
2. **weights:** a CPU Modal job confirmed the cache.
   - The first attempt failed on a missing timeout entry. It was fixed and resumed from the API, with finished phases
     skipped.
3. **reference**, vLLM 0.33.0 (after waiting for a lease):
   - oracle on 20 prompts with top-20 logprobs;
   - GSM8K 0.93.
4. **calibration**, vLLM on the AgentX harness at c4: **26,327 tok/s/GPU at p90 213 tok/s/user**, p90 TTFT 1.69 s,
   192 requests, 0 errors.
5. **engine:** Resin's gpt_oss runner, ready in 36 s.
   - AgentX c4: **8,349 tok/s/GPU at p90 46 tok/s/user**, p90 TTFT 1.98 s, 59 requests. The template engine starts
     **0.22x vLLM's interactivity** on this workload.
   - Fidelity: KL k3 0.81 on prompt and continuation, and 5.6e-4 on the continuation alone. Top-K KL 0.025, top-1
     agreement 92.1%. This is above the 1e-5 gate, so the no-regression rule was recorded as a decision.
   - GSM8K 0.91.
   - inference-observe's diagnostic pass (tap and expert counting on, never scored):
     - prefix hit rate 0.81, no KV thrash;
     - mixed prefill/decode steps 0%;
     - decode steps p50 16.5 ms;
     - experts skewed 3.7x.
6. **accounting:**
   - decode at batch 1: 3.68 ms vs a 0.63 ms floor (weights 2.79 ms vs 0.61; host gap 0.45 ms);
   - decode at batch 4: 5.40 ms vs 1.44 ms;
   - an 8k-token prefill: 411 ms vs 48 ms.
7. **winner:** a real Opus agent read the code and the measurements and proposed **28 levers** for $1.58:
   - split-KV decode attention;
   - a Hopper-native MXFP4 MoE decode kernel;
   - an exact BF16 prefill MoE;
   - mixed prefill/decode steps;
   - a persistent decode megakernel;
   - PDL;
   - a Rust host path;
   - an EAGLE-3 drafter;
   - a fidelity prerequisite lever.
8. **loop:**
   - Round 1 first ranked two inference-observe *observations* as levers: "harmless on one GPU" and "load too light".
     The run was stopped, observations were demoted to signals, stopped loops were made resumable, and the run was
     resumed.
   - Round 2 staffed the **sched** lane. A real agent changed Resin's Rust scheduler for mixed prefill/decode steps
     (decode rows ride along on prefill chunks; prefill is capped at 4096 tokens while any row decodes). Its evidence
     was the measured 0% mixed steps and 248 ms prefill vs 16.5 ms decode steps. It ran `check`, committed
     `06e8cac` and requested the gate.

**Outcome:**
- **Pause and resume.** The run paused 03:22-04:10 for lane A's batched gate. It resumed on the backfill rule, re-ran
  its reference with the A/B pass, and served the interrupted gate of `06e8cac` (mixed prefill/decode steps).
- **First verdict: rejected**, under the A/B-band rule.
- **Re-judged under the practical gate (04:43): neutral.**
  - Fidelity: no regression. Short-row top-K KL is 0.0128, identical to the accepted engine; the two failing long rows
    are excluded.
  - Accuracy: 0.90, within the reference's 0.92 ± 0.053 and the accepted engine's 0.91 ± 0.056.
  - Performance: +1.4% p90 interactivity and 4.5% better p90 TTFT, both inside noise.
- **Stopped at 04:44** near the end of its 5 h timeline. Spend: about $5.6.
- **What it proved:** the whole path ran for real, from the API to a re-judged verdict:
  - feasibility, weights, the vLLM oracle and its A/B band, calibration;
  - Resin bring-up, time accounting, the inference-observe diagnostic pass;
  - the winner pass (28 levers);
  - a real lane agent's Rust scheduler change;
  - the gate.

## Known gaps

### Stopping a job

- A stopped run keeps its GPU until Modal says the job has ended (`arc/remote_end.py`). While it waits, the phase says
  "stopping, job not confirmed ended", and an alert follows after 30 seconds.
- **A person can confirm that a job ended, and nothing checks who they are.** There is no operator token yet, so any
  program running as this user can do it. Every use is recorded (time, command, parent process), is called "confirmed
  from this computer", and sends the owner an alert. Until the token exists, no product run may be launched or left
  unattended.
- If the process that keeps the GPU lease is killed too, the GPU is freed at once.
- A process killed outright while it was starting a job always needs a person to confirm.
- None of this has been tested on real Modal. Lane GPU jobs (`arc/gpu_jobs.py`) and the lanes' own launchers are not
  covered: `infra/launcher/gpu_job.py` and `resin_gpu_tests.py` now record the app they start, but nothing checks on
  Modal that it ended before their lease is released.
- **Gated models** (Llama and others) are refused. Fetching one needs a Hugging Face token on Modal. The product
  feature is a per-customer Modal secret, and none is uploaded today.
- **SGLang as the reference** and **kar from a launcher run** are wired but not tested on GPU.

## Open decisions for the lead
1. **Lane priority on the shared cap.**
   - Launcher runs yield by a 90 s quiet-period heuristic around `arc.gpu_lease`.
   - A real waiter queue would need a change to the shared lease module.
   - Lane K's kar wrapper re-polls every 2 s, so a busy lane can starve a launcher run for hours.
2. **The template engine's own score.**
   - Resin's gpt-oss runner is at top-K KL 0.025 and GSM8K 0.91 against vLLM's 0.96.
   - The judge holds every candidate to the reference's score (at most 0.5 points below). With the engine 5 points
     below, no candidate passes until the gap closes. The engine phase records this as a decision, and the gap is
     reported.
   - Closing it: recipe and reasoning-effort parity first, then numerics.
3. **Gated models.** The stack refuses them rather than upload an HF token to Modal. It needs your OK to create an
   `arc-` Modal secret.
4. **Agent model and API budget.**
   - Lane agents use Claude Code's default model unless `lanes.agent_model` is set.
   - Caps, per run in the spec and in the app's New-run form: `max_agent_usd` per agent (default $25) and
     `max_api_usd` for all agents (default: derived, see "Setting the API caps"), reserved and metered by the
     model-API proxy; `max_job_usd` per agent for GPU jobs (default $20), within the run's `budget_usd`.
   - The winner pass is worth the strongest model.
5. **kar from a launcher run** uses kar read-only with a per-run HOME (app `arc-run-<id>-kar`), like lane K's
   `karl`. kar starts its own agents, in `dontAsk` mode with an allowlist. This is wired but untested on GPU.
6. **SGLang as the reference** returns "not implemented" in the jobs.

## The reference engine is resolved by the run
A new architecture is often only in an engine's development builds. Inkling-2 (`inkling2_loop`) is an example: vLLM
0.33.0, the pinned release, can't load it, and its recipe names vLLM 0.35.0+ nightly. So before it takes a GPU, the
reference phase walks a ladder of candidate images. Each one is pinned by its registry digest and checked on CPU
(`vllm_app.servable`: vLLM's own config loader and model registry, the calls `vllm serve` makes first; the flags
the reference jobs pass, read from `vllm serve --help` or, where the CLI needs a GPU to start, from vLLM's argument
dataclasses; and the image build itself, AgentX venv included):

1. the image the knowledge base learned for this model type (a finding with `structured.reference`);
2. the pinned release (vLLM 0.33.0);
3. the images the model's own vLLM recipe names (`recipes.vllm.ai/<org>/<model>`), plain tags first;
4. vLLM nightly;
5. SGLang, listed but not yet tried, because the reference jobs serve vLLM only.

The first image that loads the model becomes the reference for every reference job, both the oracle and calibration.
The `reference` stream records each candidate (`reference_candidate`, with its cause when it fails) and the choice
(`reference_engine`: image by digest, vLLM version and commit, source, and `nightly`), and a decision records the
same. A development build is labelled nightly in the phase summary and the report. When the run had to go past the
pinned release, it adds a finding to the knowledge base, so the next run of that model type starts at the image that
worked. If no image loads the model, the run is refused before any GPU, with every candidate's cause.

## A reference is measured once
The reference phase (the fidelity oracle and GSM8K) and the calibration phase (the bar) take a GPU hour or more. Their
results depend only on an exact key (`arc/reuse.py`):
- **reference:** model, revision, reference image by digest, hardware, the oracle prompt set's sha256 and its settings;
- **calibration:** the same model, revision, image and hardware, plus the workload, the harness version and the
  bar's serve arguments.

A run that measures one records a KB `measurement` finding with that key, citing its own `phase_done` record. A later
run with exactly the same key checks that record (`kb.verify_link`), copies the measuring run's artifacts into its
own folder, and records `reuse` in its `reference` stream and a decision. Its phase summary and report then say
"reused from run X". Any difference, such as another digest or one more concurrency point, is another key and is
measured. `python -m arc.reuse backfill <run>` derives the findings for a run that finished before this existed.

