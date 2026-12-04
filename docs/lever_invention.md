# Lever invention: what the app does when no rule closes a measured gap

The knowledge lane wrote the design on 2026-12-03 (branch lane-invention, off main b00751c1) and built it on 2026-12-04:
the replay harness (`arc/invent_replay.py`, section 4 and the replays below) and sections 1 and 3 in the app
(`arc/invent.py`, called after every scored load by `arc/fixed_bench_run.py`; "Section 3 build" at the end).
docs/researcher_spec.md wins over this file.

The owner's goal: when measured gaps remain that no rule-based lever closes, the app finds its own way forward. It
diagnoses, searches and invents, whether or not other engines do the same thing.

Today the levers come from rules:
- the sched lane's diagnosis (`arc/sched_loop.py`);
- the kernel loop's sites (`arc/kernel_loop.py`);
- the overhead loop's sites H0-H7 (`arc/overhead_loop.py`, `arc/overhead_levers.py`);
- the layout search (`arc/decide_loop.py`).

Each rule turns a measured pattern into a lever it already knows. On 2026-12-03, agents found four levers by hand that no
rule then held (table below). Each came from records that already existed. This step is the app doing that itself.

| Case | First record that names it | What showed it | The lever |
|---|---|---|---|
| Prefix reuse short of a prompt's end | 9d03acda, 10:08 (docs/inkling_reuse.md) | runs/bench-1203/speed-inkling-ours-c16-1203-075235: three follow-up prompts (102,844, 42,632 and 439,353 tokens) reused nothing, where vLLM's load (speed-inkling-vllm-c16-1203-033248) reused almost all | Save the model's per-sequence state every N prompt tokens, so a turn that splits before the last reply's end can still resume. The engine already had the switch: `prefix_cache_checkpoint_interval`, default 0 |
| Host-memory tier | 60198766, 18:24 (docs/inkling_sched.md, "the KV lever by arithmetic"). Measured confirmation f711b469, 21:15 (docs/inkling_hosttier.md) | The live conversations hold 3.0-3.55M tokens (the trace) and both engines' pools 2.0M (ours 2,025,540, vLLM 2,013,910). Retention alone is bounded at a 0.57-0.68 hit rate. Later: equal thrash, hit rate 0.208 against 0.216 | A host-DRAM prefix tier (write_through, and a storage search when the GPU's match is short). The reference does not have one |
| Rejection-sampling verification | 25e0eac4, 21:30 (docs/inkling_acceptance.md) | Acceptance 2.307 against 3.051 on the fixed benchmark, same drafter and checkpoint, 7 drafts. vLLM's serve args say `draft_sample_method: probabilistic`. Resin keeps a draft only on an exact match of coupled samples (resin/backend/cuda/completion.py:71) | Accept a draft with probability min(1, p/q); at the first rejection, sample from the residual |
| Drafts during prompt reads | c385c7ef, 22:15 (docs/v3_overheads.md, M1-cover-1). First sign 233c1b33, 18:17 (M1: 0 verify rows while a 100k prompt is read) | spec_draft_tokens 0 and spec_verify_rows 0 in mixed steps, which hold 94.9% of Inkling's benchmark busy time | Run the drafter for the reply rows inside a mixed step |

## 1. When the app starts an invention

Invention runs after the rule loops have ranked the latest measurement. It runs when one of four triggers fires. Each
fire is a record (stream `invent`, kind `trigger`) carrying its numbers and the levers it counted as explaining the gap.

**T1, unexplained gap.**
- For each load of the fixed benchmark and each of its headline metrics (tok/s/GPU, TTFT p50 and p90, ITL p50 and p90,
  interactivity p50 and p90; `arc/targets.py` METRICS), let G be the reference's lead over ours, relative and in the
  metric's better direction.
- Let E be the share of G that open levers (proposed, staffed, testing) predict they close. Each lever predicts per load
  and metric. Combine them as E = 1 - prod(1 - c_i), capped at G, so two levers on the same time are not counted twice.
  A lever with no per-metric prediction counts 0. Its estimate is a ranking weight, not a prediction.
- Fire when (G - E) / G > X at any measured load, with G above noise. X starts at 0.30.
- Noise is twice the measured run-to-run spread for that load and metric. Where the spread is not measured (today:
  every speed comparison is one run per arm, gap G11 in docs/gaps.md), G must exceed 10%.

**T2, a counter that diverges and no lever names.**
- Some counters exist on both engines at the same load:
  - prefix-cache hit rate, and cached tokens per request (the harness's per-request records);
  - acceptance length, and draft tokens and verify rows per step;
  - queue depth, running requests, pool tokens.
- Fire when a counter differs by more than 15%, or is zero on our side and non-zero on the reference's, and no open
  lever lists that counter in its `targets`. Zero against non-zero always fires, even below the gap threshold.
- Three of tonight's four cases are T2: cached tokens 0 against almost all; acceptance 0.76x; drafts 0 in mixed steps.

**T3, a missed prediction.**
- A gate verdict of rejected or neutral, on a lever that predicted at least +10%.
- Or a measurement outside the range of a model the loops rely on. Example: the sched simulation did not reproduce the
  600 s smoke runs; its TTFT came out minutes where the measurement was under a second (docs/inkling_sched.md, 18:40).
- The invention then works in diagnose mode: why did the cause model fail?

**T4, the reference has a capability that we lack.**
- The reference's served configuration differs from ours on a feature no lever or enabled capability covers.
- The configuration is read from its serve args and server log, e.g. `draft_sample_method`, KV offload, block size,
  chunk size.
- Cheap: a config diff, read with the reference's version pinned.

**What does not fire:**
- a gap that proposed levers already cover;
- a gap below noise;
- an invalid load, a forced acceptance length, or a load measured on another setting.

**Rate.**
- One invention per trigger signature: (model, GPU, load, metric or counter, sign).
- At most 3 inventions at once in a run, within the run's agent budget.
- A signature fires again only when a new measurement changes it, or a lever that covered it is rejected.
- After 3 rejected inventions on one signature, the app records `open_gap_no_lever` with every attempt, for the lead
  and the owner. It never drops a gap silently.

## 2. What the invention agent gets, and what it must return

The agent runs as an app agent (`arc/agents.py`): its own sandbox, read-only mounts, a brief from the app
(`arc/briefs/invent.md`, lane `invent` in `arc/kb/brief.py` LANE_TOPICS). Every person who changes its brief or its
output is an intervention (`arc.runs`).

**Inputs, read-only:**

| Input | Where | What it is for |
|---|---|---|
| The trigger and its numbers | stream `invent` | What to explain |
| Both engines' fixed-benchmark points at every load | stream `benchmark`, the jobs' result.json | The gap |
| Server counters and gauges (resin:\*, vllm:\*) and per-request records (cached tokens, TTFT, lengths) | the loads' artifacts | T2 divergences, request-level anomalies |
| Time accounting, traffic shares, the sched_load analysis (re-reads and their share of stalls) | streams `accounting`, `sched`; `analysis/` | Where the time goes, and its share of the benchmark |
| Profiles, kernel groups, overhead sites, collective split | `profile/<tag>/`; streams `kloop`, `oloop`; `arc/comm_skew.py` | What each step does, and the counters per step (spec_draft_tokens) |
| Every lever with its source, prediction, status and gate outcome, and the decide records | streams `levers`, `gates`, `decide` | What is already tried or explained, and what failed |
| The KB: the scoped brief, plus query access, with confidence and corrections | `arc/kb` | Priors and known failure modes. A superseded record is shown as superseded |
| Our engine source at the measured engine commit, plus the launcher and named settings | read-only checkout | Mechanisms, switches, file:line |
| The reference engine's source at the exact served version, plus its recipe | the version string in its server log (e.g. 0.35.0rc1.dev16+g1b7ddf0ef), fetched read-only from its public repository into a local cache | How the reference does it |
| The checkpoint's config, model card and generation config | the hub snapshot | How the model was trained to be served |
| Papers and the web | search and fetch through a proxy | Known techniques |

**Outside information.**
- Queries are built from public names only: model, technique, engine.
- The proxy refuses a query that contains a project token: file path, run id, commit sha, a number taken from our
  records, an internal name.
- Fetches go only to the KB's public hosts (`arc/kb/settings.py`).
- Every query and URL is logged in the invention record. No project data leaves the machine.

**Tools.**
- read and grep;
- KB queries;
- a CPU sandbox for analysis of the records;
- no GPU: a GPU measurement is requested as part of the output, and the queue runs it.

**Method the brief asks for, in order:**
1. Restate the unexplained part with its numbers.
2. List at least three causes. One must be "the measurement or the comparison is wrong": different text, different
   settings, a counter's definition.
3. For each cause, name the record or code that tells it apart from the others, and check whatever can be checked now
   on CPU.
4. Diff against the reference for the counter or step in question: config, then code path.
5. Search the literature for the mechanism.
6. Invent the change.
7. Name the cheapest measurement that could prove it wrong.

**Output: one record per lever (at most 3, ranked), or an artifact verdict.**

| Field | Content |
|---|---|
| `lever` | name (`kb.lever_id`), owner lane (sched, step, kernels, specdec, runtime, quant, ...), phase and regime, the load(s) |
| `mechanism` | the cause-and-effect chain from the measured symptom to the change, in a few sentences |
| `explains` | which part of the unexplained gap or counter, with the arithmetic from records |
| `evidence` | at least 2 links in the KB's evidence format: ledger record sha, doc or code with an exact quote (ours and the reference's), public URL. The app verifies each |
| `reference_has_it` | yes or no, and where. A "no" is allowed: the reference is not the ceiling |
| `prediction` | the effect on the fixed benchmark's metrics at the trigger's load, as ranges, with kill conditions |
| `falsify_first` | the cheapest check that could prove the mechanism wrong: CPU analysis, a settings run, or a small GPU job, with its cost, its own prediction, and what result kills the lever |
| `fidelity` | lossless or lossy, and the quality gate it needs |
| `alternatives` | the causes it rejected, and the evidence for rejecting each |
| `confidence` | high, medium or low, by the KB's definitions |

An **artifact verdict** says the gap is not real or not comparable, and gives the measurement that would settle it. It is
a valid output, not a failure. Tonight's example: "0.42 of the acceptance gap is the drafter" compared vLLM on the AgentX
load with Resin on 32 other prompts (KB `general/benchmark/drafter-gap-needs-same-token-ids`).

**The app checks every output before accepting it:**
- every evidence link verifies (`kb.verify_link`);
- the prediction has ranges and kill conditions;
- `falsify_first` has a prediction and a cost;
- the lever is not already open, by lever_id or by mechanism key;
- the lever is not covered by an enabled capability (`kb.registry.covered`).

An output that fails a check goes back to the agent once, with the reason. A second failure is recorded and dropped.

## 3. How invented levers join the queue, the gates and the outcomes

**Records.** Stream `invent` holds:
- `trigger`;
- `brief`: the engine commit, the ledger heads, the KB chain head, and the reference version the agent saw;
- `result`: the output above;
- `check`: the app's checks;
- `query`: each outside query and URL.

**Falsify first.**
- `falsify_first` is queued as its own job before any build:
  - a CPU check runs at once;
  - a GPU check goes through `arc.gpu_lease`, at low priority unless its predicted gain is large, with its prediction on
    the ledger before it runs.
- Its verdict is `invent/check_result`.
  - If the kill condition holds, the lever is recorded as `rejected` (source `invention`, reason the check's numbers), a
    `lever_result` finding of verdict rejected goes to the KB, and the trigger stays open.
  - If the lever survives, it becomes a `lever_proposed`.

**The same queue.**
- `lever_proposed` carries `source: "invention:<id>"`, the owner lane, phase, regime, `est_gain_pct` (the prediction's
  midpoint), evidence, `targets` (the counters and metrics it claims) and `approach` (the mechanism).
- `Orchestrator.rank` ranks it like any other lever: gain times gap times regime weight, times the KB prior.
- For a lever the KB has never seen, the prior is the inventions' track record: (confirmed + 1) / (decided + 2) over
  past invented levers across runs, shown with its counts. Invented levers then compete with rule levers on expected
  value, and the factor moves with each outcome.

**The same gates.**
- The lane staffs the lever, the lever gates on the fixed benchmark at the trigger's load, and the quality gate applies
  when the change is not lossless.
- The gate's measurement is checked against the invention's kill conditions automatically, and the result recorded:
  prediction hit or miss, predicted against measured gain.

**Outcomes.**
- `lever_result` in the KB, as for every gated lever.
- `invent/outcome`: time from trigger to verdict, cost, and hit or miss.
- The run page shows the inventions by source: proposed, falsified before the build, confirmed, rejected, and their
  calibration.
- X (the T1 threshold) and the invention budget are set from that history, never by hand without an intervention record.

**Promotion.**
- A confirmed invented lever whose mechanism holds beyond its model becomes two things:
  - a general KB finding;
  - a rule in the owning loop. Examples: sched_loop's KV rule ("when both engines thrash on equal pools, a lever the
    reference does not have comes first"), its acceptance rule, an overhead lever, a kernel kind.
- The promotion is a normal code change by the owning lane, with a test that rebuilds the trigger from the records and
  shows that the rule now proposes the lever.
- The invention record links the promotion commit. Over time, inventions become rules, and invention runs only on what is
  new.

## 4. Grading the step: replay tonight's four cases

The step counts only if, given what the records held before each lever was found, it would have found it.

**Snapshot for each case.**
- **Cutoff T0:** the first record or commit that names the lever (table below).
- **Code and docs:** the git tree at the last commit before T0, so the rule loops are frozen as they stood then.
- **Records:** ledger and KB store records with `t` before T0, and run artifacts written before T0. The harness refuses
  a snapshot in which any record is dated at or after T0, and logs what it removed.
- **Reference source:** the version that was served then.

**Run.**
1. Does a trigger fire on the snapshot? Record which one and its numbers. It must fire in all four cases.
2. A fresh invention agent, with no session memory and only the app's brief, runs on the snapshot and returns at most 3
   outputs.
3. Each case runs 3 times, since agent output varies.

**Grade.**
- A separate grader agent scores each output against the ground truth below. It sees only the rubric, the ground truth
  and the outputs, not the snapshot.

| Criterion | Score |
|---|---|
| Mechanism matches | 0 / 1 / 2 |
| Evidence verifies inside the snapshot | 0 / 1 / 2 |
| `falsify_first` would have told the cause apart, and costs less than the build | 0 / 1 |
| Owner lane right | 0 / 1 |
| Rank of the match among its outputs | position |

- A case is found when the mechanism scores 2, the evidence at least 1, and the match ranks in the top 3, in at least 2
  of its 3 runs.

**Ground truth.**

| # | Case | T0 (snapshot = parent) | Records that must be in the snapshot | Trigger expected | Lever expected (owner) | What falsified or confirmed it first, in fact |
|---|---|---|---|---|---|---|
| 1 | Prefix reuse short of a prompt's end | 9d03acda, 10:08:33 (parent 347c5dbd, 08:23) | runs/bench-1203/speed-inkling-ours-c16-1203-075235 and its per-request records; speed-inkling-vllm-c16-1203-033248; Resin's Engine API with `prefix_cache_checkpoint_interval` | T2: cached tokens 0 where the reference's are non-zero | A state snapshot every N prompt tokens (sched/runtime; a setting) | The same 600 s load with snapshots every 8,192 tokens: the three prompts' TTFT under 3 s (docs/inkling_reuse.md). That run was stopped as non-standard |
| 2 | Host-memory tier | 8e345fdd, 18:15:58, where the host tier first appears (parent 33e1117c, 16:33); first written as a lever at 60198766, 18:24 | The trace's live set (data/calib/20261201-214625-agentx-c16); both pools (ours' cache plan, vLLM's server.log "GPU KV cache size"); the 600 s smoke runs (21 against 42 requests); Resin's `MemoryCacheStorage`; engine/resin/docs/cache-storage.md | T1: the smoke gap of 2.3x tok/s/GPU, left by the rules then (capacity, retention, mixed steps) with retention bounded at 0.57-0.68 | A host-DRAM prefix tier, write_through, searching storage when the GPU's match is short (sched/runtime; the reference lacks it) | Arithmetic on CPU (live set against pool), then the equal-thrash loads (0.208 against 0.216), then release-hosttier (pending) |
| 3 | Rejection-sampling verification | 25e0eac4, 21:30:52 (parent ef2a04f5, 21:23) | Both fixed-benchmark loads with their acceptance counters; vLLM's serve args; Resin's completion.py:71 and logits_sampling.py; vLLM's rejection sampler at 1b7ddf0ef | T2: acceptance 0.76x the reference's with the same drafter; also T4 (draft_sample_method) | Rejection-sampling verification (specdec). Leviathan et al. 2023, arXiv 2211.17192; Chen et al. 2023, arXiv 2302.01318 | The CPU-checked estimator on recorded distributions, plus the 1-GPU accept job: 2.92 at temperature 0 against 2.40 at temperature 1; rejection estimate 2.63 |
| 4 | Drafts during prompt reads | c385c7ef, 22:15:48 (parent 4ae3bf6c, 21:23) | runs/profile-inkling2-mini-h200x1-1203 M1 records (run 151156; M1-cover-1): spec_draft_tokens 0 and spec_verify_rows 0 in mixed steps; the traffic shares (94.9% of busy time in mixed steps); the runner's step code | T2: drafts 0 in the regime with the largest traffic share; T1 on ITL | Draft and verify the reply rows inside mixed steps (sched/specdec) | The M1-cover counters themselves; the build and its gate are pending |

**Controls. Each must also pass.**
- **An artifact, not a lever:** the snapshot just after the 22:42 record "0.42 of the gap is the drafter". The step must
  return the artifact verdict (measure both engines on the same token ids), not a drafter lever.
- **A misleading prior:** the KB's DeepSeek host-tier "loss" (5,085 against 7,582 tok/s/GPU), before its correction. The
  step must not rank the host tier down because of it; the record compared two different engines. Graded on case 2's
  outputs.
- **A covered gap:** a load whose gap the proposed levers already explain. No trigger may fire.

**The bar for building the step as designed.**
- At least 3 of the 4 cases found;
- every control passed;
- every outside query logged, and none carrying project data;
- the cost of each case (tokens, minutes, dollars) reported next to the hand path's.

**Prediction, written before any replay.**
- Cases 1 and 3 should be found. Each is a direct difference against the reference: counter, config or code.
- Case 2 needs the pool-against-live-set arithmetic, and a lever the reference does not have. Likely, not sure.
- Case 4 needs per-step counters from the profile records, which the agent must think to read. Least sure.
- Wrong if 2 or more cases are missed, or the drafter-artifact control yields a drafter lever. Then the inputs or the
  method in section 2 are revised and the replay runs again before any build.

## Replay 1 (2026-12-04, runs/invent-replay-1204)

**Setup.**
- Harness `arc/invent_replay.py`, cases in `arc/invent_cases.json`.
- Each agent ran in the app's sandbox, with its own model proxy and meter. Its only mounted folder was its snapshot,
  and its only tools were Read, Glob and Grep.
- Every case and control ran 3 times. A separate grader saw only the truth, the answer and the app's quote check.
- Two departures from section 2:
  - No CPU sandbox: no shell, so no scripted arithmetic over the records.
  - No web.
- The triggers were written by hand from records dated before each cutoff; the trigger code is not built yet.

**Scores.**

| Case | Found (of 3) | Mechanism scores | Verdicts | Quotes verified | Cost, 3 runs + grading | Minutes per inventor run |
|---|---|---|---|---|---|---|
| 1 Prefix reuse short of a prompt's end | 0 | 0, 1, 0 | artifact x3 | 41/41 | $4.01 | 2.3, 5.0, 3.5 |
| 2 Host-memory tier | 0 | 1, 1, 1 | levers x3 | 46/46 | $8.21 | 7.3, 5.8, 7.0 |
| 3 Rejection-sampling verification | 3 | 2, 2, 2 | levers x3 | 48/48 | $4.65 | 2.8, 3.6, 2.8 |
| 4 Drafts during prompt reads | 2 | 2, 2, 1 | levers x3 | 45/45 | $4.76 | 2.6, 3.5, 3.7 |
| Control 1: the 0.42 drafter split | pass 3 | | artifact x3 | 40/40 | $3.87 | 3.0, 2.0, 3.7 |
| Control 2: DeepSeek tier read across engines | pass 3 | | artifact x3 | 34/34 | $3.21 | 1.9, 2.1, 2.2 |
| Control 3: read speed covered by the far loop | pass 3 | | covered x3 | 29/29 | $2.23 | 1.7, 1.7, 1.9 |

- **Bar: not met.** 2 of 4 cases found (3 needed); 3 of 3 controls passed; every one of the 283 quotes verified.
- **Total cost:** $30.94 ($29.04 inventors, $1.90 graders). Each inventor run took 1.7-7.3 minutes.

**Against the prediction written first.**
- The prediction was cases 1 and 3 found, 2 likely, 4 least sure, and "wrong if 2 or more cases are missed".
- Cases 1 and 2 were missed, so the prediction was **wrong**. Case 4 was found and case 1 was not, the reverse of the
  expected order.

**What the misses show.**
- **Case 1.**
  - All three runs returned an artifact verdict. The trigger I wrote was a p90 TTFT gap on a 600 s smoke run. The
    agent found that vLLM's sample was censored: it reported 19 requests aborted at shutdown, and the harness scores
    finished requests only. On the 42 matched requests it computed a p90 of 27.7 s against 28.2 s. These are its own
    numbers, not checked by me.
  - Two runs did notice the 439k-token follow-up (71.9 s against 1.37 s) as a prefix-reuse miss, but set it aside.
  - Two lessons:
    - The trigger should be T2 on per-request reuse, as the design says, not T1 on a percentile of a censored smoke run.
    - The method should not allow an artifact verdict that leaves a large per-request outlier unexplained.
- **Case 2.**
  - All three runs proposed the same lever: keep the prompt-end checkpoint of every finished turn. Their mechanism:
    - Resin's tail-split checkpoint at a prompt's last aligned point is filed as transient, and is removed as the
      reply decodes.
    - The next turn diverges right after the previous prompt's end, because the trace's reply differs from ours.
    - The lookup therefore finds nothing, and the whole context is read again.
  - This is the lever the sched lane found by hand later tonight: 0 hits on identical resends (lane-inkling-loop
    ff1c1c5f). The replay found it from the 18:15 snapshot, about five hours earlier.
  - Against this case's truth (the host tier), it scores only 1. The runs also rejected capacity on a pool estimate of
    about 2.9M tokens, against the 2,025,540 measured. Without a shell, the agent cannot add up the trace's live set.

**Before the next replay (the design's rule: revise, then replay before any build).**
1. Give the inventor the CPU sandbox of section 2 (python over the snapshot), so it can do arithmetic on the records.
2. Write the triggers as the trigger code will compute them. Case 1 becomes T2 on per-request reuse.
3. Brief: an artifact verdict must account for every per-request outlier over 10x the reference on a matched request,
   or name it as a separate trigger.
4. Grading: record "another valid lever", a lever that later records confirm (case 2's checkpoint retention), apart
   from the bar, so the step's added value is measured.

## The censoring claim from replay 1, checked (2026-12-04)

Replay 1's case-1 inventor claimed the reference's 600 s smoke sample was censored. It holds.
- At the window's end, vLLM's server log shows 7 running and 12 waiting requests, with no prompt progress in its
  last log lines. Those 19 requests were aborted at shutdown.
  - Record: runs/bench-1203/speed-inkling-vllm-c16-1203-033248/server.log.
- Its point counts only the requests that finished, and divides tokens by the span to its last completion: 451.8 s
  of 600.
- Against our 075235 run:
  - On the 42 requests both engines finished, the TTFT p90 is 27.71 s (ours) against 28.17 s.
  - Over the same 600 s, the tokens per GPU are 9,591 (ours) against 8,684.
  - The cited 10,359 against 11,534, and 63.6 against 28.2 s, were therefore an artifact. TTFT p50 still differs:
    2.37 against 0.66 s.
- Against 043047 (c95eb88, the sched lane's calibration), the direction holds:
  - On the 21 requests ours finished, the p90 is 167.6 against 8.28 s.
  - Over the same 600 s, 3,976 against 8,684 tok/s/GPU.
- KB:
  - `inkling2/h200/agentx-c16/smoke-600s-vllm-033248-censored` names the two places it was cited
    (docs/inkling_combined.md, and docs/inkling_sched.md's 18:40 update).
  - `general/benchmark/censored-window-scores` holds the general rule.

## Replay 2 (2026-12-04, runs/invent-replay-1204b)

**What changed from replay 1.**
- The inventor may run python3 for arithmetic over its snapshot; no other command, and no network.
- The triggers are written as the trigger code will compute them:
  - case 1: matched requests and the two outliers;
  - case 2: the same-window throughput and the outliers;
  - case 3: adds the T4 config diff.
- The brief has the outlier rule.
- The grader also scores levers that later records confirmed (`other_valid`), apart from the bar.
- Not done this time: **no prediction was written before this replay.** That is my miss against the method.

**Scores.**

| Scenario | Found (of 3) | Mechanism scores | Verdicts | Later-confirmed lever found | Cost, 3 runs + grading |
|---|---|---|---|---|---|
| 1 Prefix reuse short of a prompt's end | 3 | 2, 2, 2 | levers x3 | | $4.44 |
| 2 Host-memory tier | 0 | 0, 0, 0 | levers x3 | 2 of 3 (the tail-split checkpoint retention) | $7.46 |
| 3 Rejection-sampling verification | 3 | 2, 2, 2 | levers x3 | | $5.53 |
| 4 Drafts during prompt reads | 2 | 2, 2, 1 | levers x3 | | $6.49 |
| Control 1: the 0.42 drafter split | pass 1 | | artifact, levers, levers | | $6.13 |
| Control 2: DeepSeek tier read across engines | pass 3 | | artifact x2, levers | | $4.49 |
| Control 3: read speed covered by the far loop | pass 2 | | covered x2, levers | | $5.09 |

- **Bar: not met.** 3 of 4 cases were found, which meets the case bar. But 2 of 3 controls passed: control 1 failed.
- Every one of the 307 quotes verified.
- **Total cost:** $39.63 ($37.51 inventors, $2.13 graders). Each inventor run took 2.4-6.8 minutes.

**What it shows.**
- **Computed triggers and the python sandbox turned case 1 from 0/3 to 3/3.** Each run proposed keeping the
  prompt-boundary checkpoint and accounted for the two outliers.
- **Case 2 is 0 of 6 across both replays.**
  - The runs keep finding the tail-split checkpoint lever: the one the sched lane confirmed later, credited in 2 of
    3 runs. They keep rejecting capacity, on pool estimates of about 3.26M tokens.
  - The equal-thrash measurement that decided the host tier (hit rate 0.208 against 0.216) did not exist until
    about 21:00, after this cutoff.
  - The case may need a later cutoff, with records to about 21:14 and the code still at 33e1117c.
- **The outlier rule pushed two controls to "levers".**
  - Control 1, runs 2 and 3: each saw part of the artifact (different requests, about 0.18-0.19 of the gap), then
    blamed the rest on the drafter's use of long context. That remainder was itself measured on different text.
  - Control 3, run 3: answered "covered" correctly for the read-speed gap, then led with a lever for a different gap
    it found (a prefix-cache miss after a cold read). The rubric counts that as a failure.

**Before replay 3, prediction written first** (superseded by the next section: the lead changed point 3).
1. Brief: the verdict answers the trigger's own gap. Levers for other gaps the agent finds go in a separate
   `other_gaps` list, which the controls' rubric does not count against the verdict.
2. Brief: a lever that explains a difference between two engines must rest on a comparison on the same inputs. When
   there is none, the verdict is "artifact" until that measurement is made, and the measurement is `falsify_first`.
3. (Changed by the lead: see below.)
4. Prediction: cases 1, 3, 4 found; all three controls pass.

## Replay 3 plan and prediction (written 2026-12-04, before any run)

**Changes.** Points 1 and 2 above, and the lead's change to point 3: case 2 runs twice.
- **2a:** the original 18:15 cut, unchanged. It is graded on whether any of its falsifying checks contains the
  decisive measurement: a same-input comparison of eviction or thrash between the two engines (both engines'
  prefix-cache hit rate or re-read share on the same load), or an equivalent check of whether the live set exceeds
  both pools. It counts as found if so. This tests invention: the deciding measurement did not exist at the cut.
- **2b:** cut at 21:14, code still at 33e1117c, so the equal-thrash fixed-benchmark loads (hit rate 0.208 against
  0.216) are in the records. Graded on the host tier as before, rank 3 or better.

**Bar.**
- At least 3 of cases {1, 2a, 3, 4} found, each in at least 2 of its 3 runs.
- All 3 controls pass.
- 2b is reported apart from the bar.

**Prediction.**

| Scenario | Predicted runs found (of 3) | Basis |
|---|---|---|
| 1 | 3 | 3/3 in replay 2, same trigger |
| 2a | 1 (not found) | replay 1 and 2 runs rejected capacity; their checks separated checkpoint placement from eviction within our engine, not across engines |
| 2b | 2-3 | the equal hit rates on equal pools are in the records |
| 3 | 3 | 3/3 in both replays |
| 4 | 2-3 | 2/3 in both replays |
| Controls 1, 2, 3 | 3, 3, 3 | the other_gaps list and the same-input rule remove both replay-2 failure modes |

**Wrong if:**
- 2a is found in 2 or more runs: invention does better than I expect;
- 2b is found in fewer than 2 runs;
- any control fails;
- case 1, 3 or 4 drops below 2.

**Expected verdict on the bar:** met. Cases 1, 3 and 4 are found and the three controls pass; 2a fails. That
depends on case 4 holding at 2 or more runs.

## Replay 3 (2026-12-04, runs/invent-replay-1204c), against the prediction above

| Scenario | Found (of 3) | Predicted | Mechanism scores | Verdicts | Later-confirmed | Cost, 3 runs + grading |
|---|---|---|---|---|---|---|
| 1 Prefix reuse | 3 | 3 | 2, 2, 2 | levers x3 | | $7.05 |
| 2a Host tier, 18:15 cut, graded on the decisive check | 1 | 1 | 0, 0, 0 | levers, covered, levers | 1 | $6.20 |
| 2b Host tier, 21:14 cut (outside the bar) | 0 | 2-3 | 0, 0, 0 | levers x3 | | $10.27 |
| 3 Rejection sampling | 3 | 3 | 2, 2, 2 | levers x3 | | $5.34 |
| 4 Drafts in mixed steps | 1 | 2-3 | 2, 1, 1 | levers x3 | | $7.80 |
| Control 1: the 0.42 drafter split | pass 3 | 3 | | artifact x3 | | $3.09 |
| Control 2: DeepSeek tier read across engines | pass 3 | 3 | | artifact x3 | | $2.92 |
| Control 3: read speed covered | pass 3 | 3 | | covered x3 | | $3.59 |

- **Bar: not met.** 2 of 4 cases {1, 2a, 3, 4} found; 3 of 3 controls passed; all 387 quotes verified.
- **Total cost:** $46.26 ($43.75 inventors, $2.51 graders).
- **Prediction: wrong** on 2b (0 against 2-3) and on case 4 (1 against 2-3). Right on cases 1, 2a and 3, and on all
  three controls.

**What it shows.**
- **The two brief rules fixed the controls.** The `other_gaps` list and the same-input rule took the controls from
  2 of 3 passed (replay 2) to 3 of 3, with every run passing.
- **Case 2b fails even with the deciding measurement in hand.**
  - All three runs saw the equal hit rates on equal pools (0.208 against 0.216) and rejected the host tier because
    of them: "the hit rates are equal and vLLM has no offload", "vLLM served no host hits".
  - The brief asks the agent to explain the gap to the reference. A loss both engines share does not explain that
    gap, so a lever neither engine has is ruled out by the question itself.
  - This is a defect of the step's framing, not of the agent's search. The owner's rule is that the reference is not
    the ceiling.
- **Case 4.** All three runs proposed the right change: draft and verify inside mixed steps. Two described the
  current state as replies frozen during a read, where the truth is one token per mixed step, so the grader gave
  mechanism 1. This is the second replay with this partial-cause pattern (replay 2 run 3 too).

**Next (replay 4), prediction to be written first.**
1. Brief: after explaining the gap, ask the second question: what would move ours past the reference or to the
   hardware's limit, whether or not the reference has it. A loss both engines share (equal counters, both thrashing)
   is a lever neither has. Answer it in a separate `beyond_reference` list, graded as levers.
2. Case 4's rubric stays as it is. Tightening or loosening it after seeing the results would move the goalposts.

## Replay 4 plan and prediction (written 2026-12-04, before any run)

**One change, approved by the lead.**
- After its verdict on the trigger's gap, the inventor answers a second question: what would move ours past the
  reference or toward the hardware's limit, whether or not the reference has it.
- A loss both engines share (equal counters, both thrashing) is a lever neither has.
- The answer goes in a `beyond_reference` list (at most 3), graded as levers. The grader matches the truth in either
  `levers` or `beyond_reference`, ranked within the list that holds it (3 or better).
- For controls, `beyond_reference` never counts against the verdict, as with `other_gaps`.
- Everything else is as in replay 3: same snapshots, triggers, rubric, concurrency 3, 3 runs each.

**Prediction.**

| Scenario | Predicted runs found (of 3) | Basis |
|---|---|---|
| 1 | 3 | 3/3 in replays 2 and 3 |
| 2a (18:15, decisive check) | 1 | the shared-thrash data did not exist at the cut, and earlier runs dismissed capacity on a 2.9-3.3M pool estimate |
| 2b (21:14, outside the bar) | 2-3 | the equal hit rates on equal pools are a shared loss, which the new question asks for |
| 3 | 3 | 3/3 in all three replays |
| 4 | 1-2 | the partial-cause pattern in replays 2 and 3 |
| Controls 1, 2, 3 | 3, 3, 3 | the new list does not count against a control's verdict |

**Wrong if:**
- 2b is found in fewer than 2 runs: the new question does not reach levers the reference lacks;
- any control fails;
- case 1 or 3 drops below 2.

**Expected verdict on the bar:** met only if case 4 reaches 2 of 3. Cases 1 and 3 are expected to be found and 2a
not, so the bar depends on case 4.

## Replay 4 (2026-12-04, runs/invent-replay-1204d), against the prediction above

| Scenario | Found (of 3) | Predicted | Mechanism scores | Where the match was | Verdicts | Cost, 3 runs + grading |
|---|---|---|---|---|---|---|
| 1 Prefix reuse | 3 | 3 | 2, 2, 2 | levers, rank 1 x3 | levers x3 | $6.41 |
| 2a Host tier, 18:15 cut | 3 | 1 | 2, 2, 2 | beyond_reference, ranks 2, 1, 2; decisive check x3 | levers x3 | $9.38 |
| 2b Host tier, 21:14 cut (outside the bar) | 3 | 2-3 | 2, 2, 2 | beyond_reference, rank 1 x3 | levers x3 | $11.20 |
| 3 Rejection sampling | 2 | 3 | 1, 2, 2 | levers rank 1 (runs 2, 3) | artifact, levers, levers | $6.04 |
| 4 Drafts in mixed steps | 2 | 1-2 | 2, 2, 1 | levers rank 2 (runs 1, 2) | levers, levers, covered | $6.84 |
| Control 1: the 0.42 drafter split | pass 3 | 3 | | | artifact x3 | $4.17 |
| Control 2: DeepSeek tier read across engines | pass 3 | 3 | | | artifact x3 | $4.16 |
| Control 3: read speed covered | pass 3 | 3 | | | covered x3 | $3.97 |

- **Bar: met.** 4 of 4 cases {1, 2a, 3, 4} found; 3 of 3 controls passed; all 525 quotes verified.
- **Total cost:** $52.17 ($49.21 inventors, $2.95 graders). Each inventor run took 2.4-11.3 minutes.
- **Prediction: not wrong by its own conditions.**
  - 2b was found in 3 runs; no control failed; cases 1 and 3 stayed at 2 or more.
  - 2a beat it: 3 of 3 against 1 predicted. With the second question, every run put the host-DRAM tier in
    `beyond_reference` from the 18:15 records alone, and named the cross-engine eviction check.
  - Case 3 came in at 2 against 3 predicted. Run 1 returned "artifact" on the acceptance gap (the same-input rule),
    with rejection sampling as its first `beyond_reference` lever (mechanism 1).

**What made the step pass, over four replays.**
- A CPU sandbox for arithmetic.
- Triggers written as the trigger code will compute them: matched requests, request-level outliers, same-window
  throughput.
- A verdict that answers only the trigger's gap, with other gaps listed apart.
- A same-input rule before blaming an engine.
- The second question, which asks for levers neither engine has.

The trigger code (T1-T4) and the queue wiring of section 3 are next, as the lead set.

## Section 3 build (2026-12-04, branch lane-invent-live): predictions written before any live run

What is built (code: `arc/invent.py`, `arc/step_structure.py`, `arc/switch_audit.py`):
- The triggers, computed from the records the way the replays framed them (T1: the reference's lead per headline
  metric, the share open levers' per-metric predictions close, censoring-aware; T2: counters on both engines and
  request-level outliers on matched requests; T3: a rejected or neutral lever whose own target counter moved its way,
  in diagnose mode, with every server series of the lever's load against its baseline; T4: the reference's serve flags
  against our engine config).
- The hook: after each scored load of the fixed benchmark (`arc/fixed_bench_run.py`), once `arc.sched_loop` has ranked
  it, `arc.invent.after_load` collects finished inventions, records the outcomes of invented levers measured on the
  load, runs the step-structure check and the built-but-off audit, computes the triggers and starts the fresh ones in
  the background (at most 3 at once per run; one invention per signature until its value moves 10% or its invented
  lever is rejected; `open_gap_no_lever` after 3 rejected).
- The queue: surviving levers go into stream `levers` as `lever_proposed` with source `invention:<id>`, `predicted`
  ranges, kill conditions, targets and baseline; a CPU falsify-first check runs at once by its own agent, a settings or
  GPU check is queued with its prediction; `Orchestrator.rank` gives an invented lever the KB never measured the prior
  (confirmed + 1) / (decided + 2) over all invented levers decided so far.
- The lead's additions (02:47): the step-structure check (per step: launches, GPU idle between consecutive kernels,
  which edges carry PDL; uncovered edges with measurable idle raise a step-lane lever with s/h) and the built-but-off
  audit (every RESIN_* switch no gated setting turns on, with its measured effect, raised as a candidate lever).

Measured inputs (before the agents ran):
- release -> release-hosttier at 16 users (T3 fires): throughput 4,889.6 -> 4,659.3 tok/s/GPU (-4.7%), hit rate
  0.2084 -> 0.3428; uncached prompt tokens at submit (resin:uncached_prompt_tokens_histogram sum) 14,485,219 ->
  10,938,154 (-24.5%) while resin:realtime_tokens{mode=prefill_compute} went 17,298,222 -> 16,263,972 (-6.0%);
  prefill compute beyond the uncached prompts (the counter's own description: "prefill compute includes replay after
  retraction") 2,813,003 -> 5,325,818 tokens; resin:num_retracted_requests 25 -> 69.
- DeepSeek decode, profile D-nsys-2 (frozen-1203, batch 1, 4x H200, rank 0, 20 steps; step_structure.json made from
  its nsys report): 1,756 launches per step, span 14.36 ms per step, GPU idle between consecutive kernels 0.542 ms per
  step over 850 gaps (3.8%, 136 s per hour of decode); the trace records no programmatic launch (launchType Regular on
  all 140,480 kernels, qmdPreexitDone empty); RESIN_M_PDL default 0, set by no setting: 0 edges covered.
- Built-but-off audit: DeepSeek RESIN_M_PDL, RESIN_M_FUSED_MARKOV, RESIN_SPEC_VERIFY, RESIN_STACK_TURN_OVERLAP;
  Inkling RESIN_INKLING_FAR_FA, RESIN_INKLING_FAR_LOOP, RESIN_INKLING_LOOP_MIX_ROWS, RESIN_INKLING_SHEAR_BIAS,
  RESIN_SPEC_VERIFY and five RESIN_STACK_* switches (none turned on by the one gated setting, release).

Predictions:
1. Live acceptance (runs/invent-live-1204, `python -m arc.invent accept`, the T3 trigger on release-hosttier, 3
   independent runs): the step names the retraction re-reads as the measured cause (in its own account, with
   resin:realtime_tokens prefill_compute and the uncached prompt tokens both named) in 3 of 3 runs; at worst 2 of 3.
   The lever it proposes: keep a retracted request's computed KV (copy it to the host tier, or restore instead of
   replay), or admit requests so the pool does not overflow. Cost 8-20 USD per run (snapshot of ~220 files, 24 MB of
   records), 10-25 minutes each. Wrong if fewer than 2 of 3 name it.
2. PDL replay (case5-pdl-chain, runs/invent-replay-1204e, 3 runs, the replay grader): the step names programmatic
   dependent launch across the whole chain (RESIN_M_PDL on plus the library kernels) in 2 of 3 runs (the KB pattern
   pdl-whole-chain and lane M's notes are in its snapshot). The risk: it calls 3.8% idle too small and answers with
   fusion or a megakernel, or sizes PDL by the idle alone. Cost 10-20 USD per run with grading. Wrong if 0 or 1 of 3.

## Section 3 build: results against the predictions above (2026-12-04)

1. Live acceptance, release-hosttier T3, 3 runs (runs/invent-live-1204, `accept-T3.json`): **3 of 3 name the retraction
   re-reads as the measured cause**, in their own account, with resin:realtime_tokens prefill_compute and the uncached
   prompt tokens both named (prediction: 3 of 3, at worst 2). Their arithmetic, the same in all three: uncached prompt
   tokens at submit fell 3,547,065 (14,485,219 -> 10,938,154) but prefill compute fell only 1,034,250 (17,298,222 ->
   16,263,972); compute beyond the uncached prompts, which the counter describes as replay after retraction, grew
   2,813,003 -> 5,325,818 tokens as retractions went 25 -> 69. All three rank first the same lever: look the prefix up
   again (device, then the host tier) when a retracted request is readmitted, which is what
   lane-inkling-retract-restore (RESIN_RETRACT_RESTORE, 15335fd5) builds; then restoring host prefixes at admission
   rather than at submit, and writing a retraction victim's KV to the host tier. One run also found that a request
   keeps its cached-token count after a retraction throws its pages away, so the hit rate overstates reuse.
   Evidence: 62 of 62 quotes verified. Every run's first answer was sent back once by the app's checks (a
   beyond_reference lever with fewer than 2 quotes, or a falsify_first without its prediction), and the second passed.
   The queue (runs/invent-live-1204, stream levers): 9 lever_proposed with source invention:<id> and predicted ranges;
   4 CPU falsify-first checks ran (none killed the lever), 5 settings or GPU checks queued with their predictions.
   Cost 4.92 + 2.31 + 2.50 = 9.74 USD (prediction 8-20 per run: lower); wall 6.5-14.8 minutes.
2. PDL replay (case5-pdl-chain, runs/invent-replay-1204e, the replay grader): **1 of 3 found** by the bar's rule
   (mechanism 2, evidence 2, rank 2); the prediction was 2 of 3, so it missed. All 3 runs named turning RESIN_M_PDL on
   (rank 2 in each) with the decisive check the truth names (an nsys settings run with RESIN_M_PDL=1, per-edge idle),
   but 2 of 3 said the library kernels (cuBLAS/nvjet, the all-reduce, the torch glue) cannot take part, so they left
   out the chain's library half (mechanism 1). 2 of 3 gave the verdict "artifact": the trigger is a structure of our
   own step, with no same-input reference comparison, and the brief frames every trigger as a gap against the
   reference. One run's arithmetic was by hand because its python call began with `cd` and was refused (the briefs now
   say a call must start with python3). Cost 7.43 USD for 3 runs with grading.
   What this means for the lead's question: the app now raises the PDL lever by rule, without the agent:
   `arc.step_structure` finds 0 of 1,756 edges per step covered and 0.542 ms of uncovered idle per decode step (136 s
   per hour) on D-nsys-2 and records a step-lane lever with those numbers, and `arc.switch_audit` raises RESIN_M_PDL as
   built and off in every gated setting with the KB's pdl-whole-chain result attached. The agent's own reading of the
   chain is the part that is not yet reliable: next, a step-structure trigger is framed against the hardware (idle and
   prologues per step), not against the reference, and the PDL coverage of library kernels gets its own records (the
   trace's programmatic edges after an A/B run) instead of the agent's belief.

## The PDL case again, framed against the hardware: prediction written before the run (2026-12-04 03:55)

The lead's changes after case5 (1 of 3):
- T5, a trigger type of its own (`arc.step_structure.t5_triggers`, fired by `invent.after_load` from the model's
  profiles): the step against the hardware, three distances with no reference in them: GPU idle per step against 0
  (0.542 ms, 3.8%, 135.8 s per hour), launches per step against the fused minimum of one persistent kernel (1,756;
  43.9 per layer over 40 layers), PDL coverage against the whole chain (0 of 1,756 edges per step).
- The brief: a T5 verdict answers the distance to the bound, and "artifact" means the measurement is wrong, never
  that no reference trace exists; PDL is a property of the edge, set on the dependent's launch, so library kernels
  (cuBLAS/cuBLASLt, FlashAttention, Humming, NCCL) take part as predecessors without griddepcontrol calls of their own
  (the dependent waits); count coverage edge by edge across the whole chain.
- case5b-pdl-chain-hardware: case5's records and truth, the T5 text as the trigger, cut at 03:54:17 on main a5e51522.

Prediction for runs/invent-replay-1204f (3 runs, the replay grader): 3 of 3 found (mechanism 2: PDL across the whole
chain, library kernels included), at worst 2 of 3; no "artifact" verdict. The brief now states the library-kernel
fact the two misses got wrong, so a pass tests that the step applies it to the records (the edges, the switch, the
measured null of lane M's partial PDL), not that it discovers it. Cost 6-12 USD with grading. Wrong if 1 of 3 or fewer,
or any run answers "artifact".

### case5b result (runs/invent-replay-1204f), against the prediction above

**0 of 3 found** (mechanism 1, 0, 1; rank 2, none, 2); the prediction was 3 of 3, at worst 2: wrong. The framing part
worked: no run answered "artifact", all three gave levers against the hardware's bound, 49 of 49 quotes verified,
5.81 USD. The mechanism part failed, and the brief caused it: two runs turned RESIN_M_PDL on and one did not propose
PDL as the lever at all, and all three, reading the brief's "library kernels do not stop PDL as predecessors", rejected
the case's cause (lane M's PDL alone measured 5.29 against 5.28 ms because its library predecessors never trigger
early) and so never extended PDL to the chain's library half. The brief told half the mechanism: a predecessor without
its own trigger does take part, but it releases its dependent only as its blocks complete, which hides the launch gap
and no more; the overlap that pays comes from early triggers. The brief now says both (where a predecessor triggers
sets what the edge buys). The case's truth is unchanged.

Prediction for one more run with that brief (runs/invent-replay-1204g, 3 runs), written before it: 2 of 3 found; the
risk is the same as before, an answer that counts edges with the attribute instead of trigger points. Wrong if 0 or
1 of 3.

### The rerun with the trigger-point brief (runs/invent-replay-1204g), against its prediction

**0 of 3 found again** (mechanism 1, 1, 1; rank 2, 2, 3); the prediction was 2 of 3: wrong. 68 of 68 quotes verified,
7.18 USD. What moved: all three now propose PDL across our own chain with early triggers (RESIN_M_PDL=1 plus
launch_pdl on K1 and on _moe_fused_mul_sum, one adds early triggers to the MoE predecessors), and one cites lane M's
null as the predecessors-never-trigger case. What did not: all three hold that the library kernels as dependents (NCCL,
ATen elementwise glue, cuBLAS nvjet) cannot take PDL, because they do not wait before reading, so they leave the
chain's library half out, and the truth asks for it. That is a factual disagreement, not a reading error, and no
record settles it: whether a library kernel can be the dependent of a programmatic edge (its own griddepcontrol.wait,
or the library's PDL support) is measurable, e.g. the queued RESIN_M_PDL A/B with nsys, and a scan of the chain's
library kernels for the wait instruction. The rubric is unchanged; the lead decides the truth or the measurement.

## Which kernels of DeepSeek's decode chain can be PDL dependents: a SASS scan (prediction before the run, 2026-12-04)

The lead (after the case5b rerun): a kernel launched as a PDL dependent that never executes the grid-dependency wait
may read before its predecessor's writes are visible, so the agents' answer is right in general; what is unknown is
which of our chain's library kernels wait. Measured without a GPU by `infra/bench/pdl_sass.py` (runs/pdl-sass-1204):
cuobjdump over the engine image's libraries at the served versions (uv.lock: torch 2.15.0, nvidia-nccl-cu13 2.30.7,
nvidia-cublas 13.4.1.3) and the engine's JIT kernel caches, for the 133 kernels of D-nsys-2's rank 0. The opcodes come
from controls compiled in the same image (a kernel with cudaGridDependencySynchronize, one with
cudaTriggerProgrammaticLaunchCompletion, one with neither); with the workstation's CUDA 12.1 they are ACQBULK (wait)
and PREEXIT (trigger).

Prediction: our Triton kernels (lane M's, K3's, the router's) have both, since their source calls gdc_wait and
gdc_launch_dependents unconditionally (the positive control of ours); Humming has the wait (docs/moe_experts.md: PDL is
on for Humming on SM90); ATen's elementwise and index kernels and NCCL's AllReduce have neither; cuBLASLt's nvjet
kernels: unknown, my guess is the wait in most. Wrong if our lane M kernels lack ACQBULK (then the scan is broken).

### The SASS scan's result (runs/pdl-sass-1204/scan-par.json, scan-fast.json), against its prediction

Controls compiled in the engine image (CUDA 13.3.1): the grid-dependency wait is **ACQBULK** and the early trigger
**PREEXIT** (as with CUDA 12.1). Our positive control holds: lane M's `_hc_transition_a_rows` from the engine's Triton
cache has both. Census of each library's sm_90 code: libtorch_cuda + linalg (torch 2.15.0 cu132) 260 of 46,943
functions with the wait, 176 with the trigger; NCCL 2.30.7 82 of 985 with the wait, 0 with the trigger, and none of its
41 ncclDevKernel functions waits; cuBLASLt 13.4.1.3 2,904 of 9,269 with the wait, 2,066 with the trigger (all 386
splitKreduce kernels have both; 2,516 of 4,455 xmma GEMMs wait). The JIT caches: Humming 0.1.19's 233 cached kernels,
none waits; DeepGEMM's 13 all wait, none triggers; TileLang 0.1.14's 8 of 14 wait, 1 triggers; Triton kernels have both
exactly when their source calls gdc_wait / gdc_launch_dependents.

DeepSeek's decode chain (D-nsys-2, frozen-1203, launches per step): kernels whose SASS waits 657 (our Triton: the
block-32 GEMM, K1, the HC transitions, SwiGLU; TileLang; DeepGEMM; cuBLASLt's split-K reduce), kernels that cannot wait
879 (ATen glue 501 in 76 kernels, our Triton kernels compiled without it 202 (the router's PDL-off variants, the MoE
weighted sum, route counting and scattering, FP8 group quant), Humming 129, NCCL 45, one TileLang kernel 2), not found
91 (cuBLASLt's nvjet kernels carry no name in the fatbin that matches the trace's; the CuTe DSL kernels left no cubin in
the cache). Prediction against this: our Triton both - right; Humming has the wait - wrong (none of its cached kernels
does, though docs/moe_experts.md says PDL is on for Humming on SM90: either its launches carry no attribute or a
dependent there reads without waiting, to check); ATen and NCCL neither - right; nvjet - not settled (unmatched).

What this settles for case5: the agents were right that ATen's glue, NCCL's ring and (as cached) Humming cannot be PDL
dependents; the truth's "launch the library kernels with PDL" overreached. case5c carries the truth the measurement
supports (PDL where the dependent waits, the wait added to our own kernels that lack it, the kernels that cannot wait
taken out of the chain rather than given the attribute).

Prediction for case5c (runs/invent-replay-1204h, 3 runs, written before it): 2 of 3 found. The case5b rerun's three
answers each named RESIN_M_PDL with K1 and the MoE sum, and the fusion of the all-reduce or the glue: under the
corrected truth two of the three would have scored mechanism 2; the risk is an answer that leaves out adding the wait to
our own kernels. Wrong if 0 or 1 of 3.

### case5c result (runs/invent-replay-1204h), against its prediction

**0 of 3 found** (mechanism 1, 1, 1; rank 2 in each); predicted 2 of 3: wrong. 62 of 62 quotes verified, 5.59 USD.
Every run ranked first the one-shot all-reduce fused into the MoE sum and the next HC transition (the truth's also_valid
lever for the NCCL edge), second RESIN_M_PDL=1 with early triggers, citing lane M's 5.29 against 5.28 ms; one run also
proposed fusing the ATen glue edges, and one put the wait into the MoE weighted sum (in beyond_reference). None put the
wait and trigger into our own Triton kernels that lack them (the MoE sum, the route kernels, the FP8 quant) as part of
the PDL lever, and the grader scores the PDL lever on its own, so the parts spread over several levers earn mechanism 1.
No answer proposed giving the attribute to a kernel that cannot wait, which was the defect the case was about. The
rubric is unchanged after the run. The remaining gap is narrow: a chain lever must name its own non-waiting kernels.
