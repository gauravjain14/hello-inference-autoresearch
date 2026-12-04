# Stage v3: remove every overhead that is not GPU work, by the app's own loop

Design, written 2026-12-03 between 16:38 and 16:39 PST (by `date`) by the profile-phase agent, before any code or GPU job of
this stage. Branch `lane-v3` from `lane-profile-phase-2` a85989d. `docs/researcher_spec.md` wins over this file.

The owner's words: "v3 - if cpu overheads remain - any overheads remain - they are iterated and removed here. This is also
the place where megakernels would become obvious or rewrite of parts of the stack would be warranted. Like if python
overhead is too much, what are the options - whether it's persistent graphs, cuda graphs, or whatever it is ... There should
be no gaps at all. And certain core parts from the engine need to be tuned for a model or a hardware, that is subclasses and
done. Essentially no holds barred but at the same time following the principles of templatizing."

Acceptance (owner, 16:45): the app runs everything up to v3 by itself on a new 4-GPU model.

## 1. What the stage does, in one paragraph

From v1's records it finds every place where a step's wall time is not GPU work (the GPU idle between kernels, the host
work before a launch, the launches themselves, waits on the host), ranks those **overhead sites** by time lost per hour of
the fixed benchmark's traffic (the same unit the v2 kernel loop ranks by, so both share one queue), writes an agent task for
the largest (with the evidence and a prediction), gates each change on the engine (quality rule, then the site's own
before/after profile, then the fixed benchmark), merges what passes behind a flag that defaults on only after the gate, and
measures again. A site ends `gap_closed` at its floor or `gap_stopped` with numbers, as in the kernel loop. Every step is
the app's code from a saved job; any hand fix is an intervention in the ledger.

## 2. What v1 gives v3 (measured; each record names its file)

Per window and GPU, the profile job now records (lane-profile-phase-2): step wall times per step (`step_ms`), GPU busy and
gaps (`busy_ms`, `gap_ms`, `largest_gaps_ms`), the **idle split** at the launch call of the kernel that ends each gap
(`before_launch` = the host had not launched the next work; `launched_not_started` = launched, waiting), the **host sampler**
(`host_during_idle`: the main thread's Python stacks inside the GPU-idle intervals, 500 Hz), host API calls per step
(`host_calls_per_step`: cudaGraphLaunch, cudaLaunchKernel, cuLaunchKernel, memcpy, synchronize counts and time), kernels
per step and per name, and the **sites** window (the engine function that launches each kernel, graphs off).

Overheads already measured (step = driver's median wall per `engine.step()`; busy = GPU busy per step):

| Model, scenario | Step | GPU busy | Not GPU work | Source |
|---|---|---|---|---|
| Inkling-2-Mini D4 (19 users x 100k) | 71.71 ms | 48.71 ms | **22.7 ms per step, one gap per step (21.7-22.6 ms)** | Inkling stages agent, run 1 (docs/inkling_v05_v1.md, lane-inkling-stages-next) |
| Inkling M1 (4 replies + one 100k read) | 927.1 ms | 805.6 ms | 121.5 ms per step | same |
| Inkling P1 (one 512-token prompt) | 31.79 ms | 26.79 ms | 5.0 ms | same |
| Inkling D3 (32 users) / D3-16 / D1 | 28.76 / 18.11 / 8.79 ms | 26.82 / 17.39 / 8.28 | 1.94 / 0.72 / 0.51 ms | same |
| Inkling D1, T1: one long step per window | 152.8 ms, 246.9 ms | | before a launch (idle split), host | same, run 2 |
| DeepSeek D1, frozen-1203, overlap on | 14.37 ms | 13.84 ms | 0.53 ms (gaps 0.55) | B-1, runs/profile-dsv41-h200x4-1203/profile/B-1 |
| DeepSeek D1, overlap off | | | gaps 4.84 ms per step | D-off-1, same folder |
| DeepSeek D3 (32 users) | 59.13 ms | 57.28 ms | 1.85 ms | B-1 |
| Qwen prompt reading runs eager | not measured by me | | | lead's note; the stage measures it first |

Not yet joined to a cause: none of the above has its host stacks yet (the sampler and idle split were added after these
runs). The first thing v3 does on any model is a v1 window with `host_sampling` on the scenarios that carry the weight.

## 3. What an overhead site is

A site is (scenario regime, kind, code location), with lost milliseconds per step:

| Kind | Measured by | Typical cause | Floor |
|---|---|---|---|
| H1 host before launch | idle split `before_launch`; host sampler stacks in those intervals | scheduler, input and metadata building, sampling, bookkeeping that grows with context, Python in the step | the probe's back-to-back graph-replay gap on this GPU |
| H2 launched, not started | idle split `launched_not_started` | waiting on another GPU's collective, a stream dependency, a graph upload | 0 beyond the collective's own bound (v0.5) |
| H3 launch-bound eager steps | kernels per step x launch cost vs the step; `cudaLaunchKernel` count; steps not graphed (prompt reading, mixed) | CUDA graphs off for that shape (prompt steps run eager) | graph replay of the same kernels |
| H4 host syncs (evidence, not a site: see section 10) | sync calls per step (`cudaEventSynchronize`, `cudaStreamSynchronize`; the driver's `cudaDeviceSynchronize` at window edges left out) | `.item()`, `.tolist()`, a sync per draft, per layer | one per step, the token read-back |
| H5 one-off long steps | `step_ms` max vs median, its idle split and stacks | garbage collection, checkpoints, a periodic host task | 0 (excluded from the counted steps only by the settle step, never by trimming) |
| H6 graph-internal gaps | gaps inside a replayed graph (GPU-side), kernels per step | many small kernels; node launch latency | handed to the v2 loop as a structural lever (fusion, megakernel) |

Ranking: lost ms per step x the regime's share of the fixed benchmark's steps at each load (the kernel loop's `weights()`),
summed to seconds lost per hour; one queue with v2's kernel gaps.

## 4. The levers (what an agent task asks for), each with the evidence that makes it applicable

| Lever | Applies when | What the task changes | Behind a flag |
|---|---|---|---|
| L1 graph the prompt and mixed steps | H3 on prefill/mixed regimes | CUDA graphs for chunk steps (breakable or piecewise graphs per chunk shape), template-level in the engine | yes |
| L2 persistent and batched graphs | many graph launches per step (`cudaGraphLaunch` per step), drafts launched one by one | one graph per step shape, device-side loops for draft/verify, conditional nodes | yes |
| L3 take host work off the step | H1 with stacks in the scheduler, metadata or sampling | overlap the next step's preparation with the GPU (the engine's overlap scheduler), async metadata, pinned buffers | yes |
| L4 incremental bookkeeping | H1 that grows with users x context (half the batch, half the gap) | per-step work over a request's whole history made incremental (new tokens only) | yes |
| L5 remove host syncs | H1 with more than one sync per step in its window | device-side decisions, one sync per step | yes |
| L6 rewrite the hot path | H1 stacks in Python of the step after L3/L4 | the path in the engine's native layer, or a model/hardware subclass, keeping the template | yes |
| L7 megakernel or fusion | H6 | proposed to the v2 loop with the measured gaps | v2's gate |

Each task carries: the site's numbers and stacks, the files and functions named by the stacks and the sites window, the
flag it must add (default off), the gate it must pass, and **a prediction before its first GPU run** (lost ms after, and
what proves it wrong).

## 5. The gate for each change (nothing is accepted on the agent's word)

1. Quality: the stage-wide rule (benchmark scores within 0.5 points of the reference), as for every engine change.
2. The site's own measurement: the profile job on the site's scenario with the flag off and on. A switch read at run
   time runs as `variants` in **one** engine (like for like); one read at start runs as two engine starts on the same
   setting and the same prompts (`prompts: "agentx"`). Pass: the site's idle per step down by at least half of its lost
   time or to its floor, the step's median down, and no other site up beyond the two windows' spread.
3. The fixed benchmark (the benchmark owner's run; never a fast mode): no load worse.
4. Independent review of the code (the product's PR-quality bar).

Then the flag defaults on in the integration branch, which is measured again; a regression there rolls it back.

## 6. Records

Ledger stream `oloop`: `profile` (the v1 windows used, their files and sha256), `site` (kind, regime, lost ms, evidence),
`task` (lever, brief, prediction), `gate` (each step's numbers and verdict), `gap_closed` / `gap_stopped` (with numbers),
`integration` (flag on, re-measured). Interventions in `control` (who, at, commit, what, why).

## 7. The code

- `arc/overhead_loop.py`: `OverheadLoop(orch)` with `turn()` / `more()` like `KernelLoop`; pure helpers `sites(records,
  weights)`, `rank(sites)`, `brief(site, lever)`, `verdict(before, after, site)`; state only in the ledger.
- `arc/overhead_levers.py`: the lever table above as data with each applicability rule as code.
- `arc/spec.py`: stage `v3` = v1's phases + `loop` with the overhead loop on (`spec.overhead_loop.enabled`), the kernel
  loop as configured.
- `arc/orchestrator.py` loop phase: `self.oloop.turn()` after `self.kloop.turn()`.
- The profile job (lane-profile-phase) is the measuring tool: `host_sampling`, idle split, `only`/`batch` drill-downs,
  `variants`, `prompts: "agentx"`.
- Tests: pure tests from saved records (Inkling D4 and M1, DeepSeek B-1 D1 and D3, D-off-1); a dry run of the loop with
  mocked jobs (like `test_kernel_loop_dry.py`): a site found, a task written with its prediction, a gate passed, one failed.

## 8. Prediction for the first site on Inkling D4, written before any v3 data

The site: **H1, host work before the next launch, about 22.7 ms per step at 19 users x 100,000 tokens**, inside the
engine's per-step scheduling (the sampler will show the Python frame that calls into the native scheduler or the cache
manager, since native time shows as its caller), and **growing with the tokens held** (users x context), not with users
alone. Likely cause: per-step work over each request's whole history (prefix-cache or block bookkeeping for 100k-token
requests), so lever L4.

What proves it wrong, each from one drill-down job (D4 only, `host_sampling`, idle split):
- `before_launch` under 80% of the gap (then it is H2: waiting, not host work);
- at half the batch (10 users, `batch: {D4: 10}`) the gap not between 35% and 65% of 22.7 ms (then it does not scale with
  tokens held);
- at 19 users and 50,000 tokens the gap not between 35% and 65% (then it scales with users, not tokens);
- the top sampled stacks outside the engine's step path (scheduler, cache, sampling).

If it holds, the first task is L4 on that code path, predicted to bring D4's step from 71.71 ms to under 52 ms (busy 48.71
plus D3's 1.94 ms of other host time), with D1 to D3 unchanged within 1%.

## 9. Open questions, each with its test

| Question | Test |
|---|---|
| Is the long step per window (Inkling D1 152.8 ms, T1 246.9 ms) a periodic host task or the profiler? | D1 over 200 steps with `host_sampling`: the stacks inside that one gap |
| How much of M1's 121.5 ms per step is eager launching of the prompt chunk (H3)? | M1 with the sites window and launch counts: cudaLaunchKernel per step x measured launch cost |
| Does DeepSeek with overlap on have any H1 left (0.53 ms)? | D1 and D3 with `host_sampling` on frozen-1203 |
| The floor for H1: the back-to-back graph-replay gap on H200 | a 1-GPU probe (an empty and a 1,800-node graph replayed back to back), run only on free GPUs at low priority |

## 10. Built, and what changed from the design above (written 2026-12-03 17:53 PST, by `date`)

Code on lane-v3: `arc/overhead_loop.py` (sites, weights, drill-down, briefs, the site gate, the loop),
`arc/overhead_levers.py` (the lever table and each applicability rule), `arc/overhead_mocks.py` (the profile job in dry
runs), spec `stage: "v3"` (V3_PHASES: feasibility, weights, reference, engine, accounting, loop, report; the overhead loop
must be on with the runtime or step lane), `spec.overhead_loop.profile_job` (the model's profile-job params) and
`profile_run` (a v1 run whose records v3 reads), `traffic_run` (the benchmark run whose ledger holds the traffic shares), the orchestrator's loop: `oloop.turn()` after `kloop.turn()`, and
`oloop.gate()` between a round's gates and its integration. Tests: `arc/tests/test_overhead_loop.py` (pure, from Inkling run
2's records and DeepSeek B-1's) and `arc/tests/test_overhead_loop_dry.py` (a v3 run through the real orchestrator, dry).

Corrections to the design, each from the records:

- **Host syncs are not a site.** Time inside `cudaEventSynchronize` is the host waiting while the GPU works (Inkling D4,
  run 2: 47.3 ms per step of a 68.5 ms step, against 48.6 ms GPU busy). Counting it as lost time (the first code did)
  ranked D3 and D4 by the GPU's own work. What a sync costs is the host work after it, which is H1; the sync count goes into
  H1's evidence and makes L5 applicable.
- **One-off long steps are taken out of the typical step's idle.** The idle split is a window average; Inkling D1's one
  152.8 ms step put 3.54 ms per step into "before the launch" for a step whose typical idle is 0.5 ms. H5 now holds the
  one-off excess, and H1/H0/H2 keep the rest; a window's sites add up to its idle (tested on D4: 19.562 ms).
- **H6**: idle in gaps shorter than the split's 0.5 ms threshold (between a graph's kernels) is its own kind (L7, L2).
- **Records**: the newest per scenario across the run's (and `profile_run`'s) profile jobs; windows recorded under nsys
  or ncu are left out (the tool's timing), and so are the site gates' own jobs. A drill-down at the shape that ran
  supersedes its scenario's record; the other shapes are its scaling.
- **The first D4 measurement could not have classified the gap.** Inkling D4 run 2's raw recording (arc-results volume,
  profile/inkling-2-mini-h200x1-1203-151156/A/prof_8_rank0.json.gz): every idle interval of 0.5 ms or more ended with
  "Memcpy HtoD (Pinned -> Device)" (the next step's inputs), and the recorder kept only launch calls, so 17.83 of the
  19.56 ms per step matched nothing (H0). Fixed in lane-profile-phase-2 92a77d8 (copy and memset calls kept; the split
  names what ended each kind). So the loop's first act on D4 is a drill-down, not a lever.
- **Measure before a lever.** A site whose kind is not measured (H0), whose host stacks were not sampled, or (a decode
  step) whose scaling is not measured gets a drill-down first: the scenario host sampled at the shape that ran, at half
  the users and at half the tokens, in one engine start, each shape's prediction on the ledger before the job and its
  verdict after (`drill_planned`, `drill_result`). L4 is proposed only when the lost time at half the tokens is 0.35-0.65
  of the full shape's (half the users decides it only when tokens were not varied, and the brief says so).
- **Weights**: the benchmark lane's traffic shares (ledger stream `accounting`, kind `traffic_shares`, in the v3 run's
  ledger or `overhead_loop.traffic_run`'s: `{"shares": {"<kind>/<users>/<tokens>": share, ...}, "source": "<file>"}`;
  kind decode, prefill or mixed; users the requests in the step; tokens the context each holds for decode, the depth
  read for prefill, the prompt's length for mixed; shares of the load's engine wall time, summing to 1); each traffic
  regime goes to the nearest measured scenario (same kind, users and tokens on a log scale). Without them: the run's workload regime (prompt work vs decode at the benchmark's concurrency; context
  not in it, so decode goes to the nearest users). Without either: not weighted, and every site says so.
- **Phase of an overhead lever**: the accounting row its time is in ("host gap" for decode, "prefill" for prompt and
  mixed steps), so the orchestrator's gate reads the right row.

The D4 prediction (section 8) is tested by Inkling run 3's drill-down (lane-inkling-run3: the same three shapes, host
sampled, on the recorder with 92a77d8); its own prediction for the 50,000-token shape is the opposite of section 8's
(0.75-1.25 of the full shape's against 0.35-0.65), so the one measurement decides between them.

### Measure where the benchmark spends its time (written 2026-12-03 19:03 PST by `date`, after the bench lane's DeepSeek shares)

The bench lane's traffic shares of our DeepSeek frozen-1203 c16 load (client side) put 58.7% of busy time in decode at
3-11 users holding 86k-221k tokens, 41.1% in mixed steps (4-11 replies while a 76k-221k prompt is read), 0.25% in
prompt-only steps; no profile scenario was near most of it (KB method/profile-scenarios-from-traffic-shares). So the loop
now covers the traffic before it ranks: `coverage()` lists the regimes with at least `cover_min_share` (2%) of the time
that no measured scenario is within a factor of two of (users and tokens, same kind); `cover()` measures the largest
kind's regimes in one profile job (D4 shapes for decode, M1 for mixed, P2 for prompt-only; the benchmark's own requests,
host sampled), each shape predicted before the job (step within 25% of the client's step for that regime, GPU idle under
5%), its verdict after (`cover_planned`, `cover_result`). A shape is then a measurement of its regime: it takes the
traffic's weight and can be a site; its levers use the scaling measured on its scenario's full shape.

### Section 8's prediction, measured (written 2026-12-03 21:13 PST by `date`)

Inkling run 3's drill-down (run inkling-2-mini-h200x1-1203-183522, profile/D4-drill: one engine, host sampled, the
recorder with copy calls 92a77d8, setting release, the benchmark's own first turns; fixtures arc/tests/fixtures/v3/
inkling_run3_*.json), read with arc/overhead_loop.py:

| Shape | Driver step (median) | GPU busy | Idle per step | Before the launch | Ended by |
|---|---|---|---|---|---|
| D4@b19 (19 x 100k) | 70.165 ms | 50.124 ms | 18.435 ms | 16.502 ms (89.5%), H1 | Memcpy HtoD (Pinned -> Device), the next step's inputs |
| D4@b10 (10 x 100k) | 29.878 ms | 29.731 ms | 0.333 ms | 0 | - |
| D4@b19p50000 (19 x 50k) | 35.803 ms | 35.268 ms | 0.671 ms | 0 | - |

- Host work before the launch: **held** (89.5% of the idle, wrong-if under 80%). The top sampled stacks are in the
  engine's step path: resin/backend/cuda/staging.py host/copy_into from graphs.run (44% of 18 idle samples),
  slab.graph_plan_inputs in Inkling's _graph_forward (17%); 33% is the profile driver's own step wrapper.
- Growing in proportion with the tokens held: **wrong** on both half shapes. Predicted 0.35-0.65 of the full shape's host
  time at half the users and at half the tokens; measured 0.0 and 0.0 (the half shapes hold 1.0M and 0.95M tokens, the
  full one 1.9M). The run-3 lane's competing prediction for 19 x 50k (0.75-1.25, it does not grow with the tokens held) is
  wrong too. The host work switches on past a size between about 1M and 1.9M tokens held (a staging buffer, a pool, a
  path that changes), so the step is 2.4x the 10-user one, not 1.9x.
- What the loop does with it (fixed in arc/overhead_loop.py scaling(): a recorded shape with no site of the kind is a
  measured 0, not "not measured"): levers L4 (the why names the threshold: find the size first), L5 (2.2 syncs per step),
  L3, L6. Section 8's "L4 brings D4 from 71.71 to under 52 ms" was resting on the proportional model; the floor of this
  site is the 10-user-like idle (under 1 ms), so removing it would take the step to about 52-53 ms (busy 50.1 + under 2).
- Weight in the benchmark: the bench lane's Inkling traffic shares (fixedbench-inkling-2-mini-h200x1-1203, release c16,
  client side) put 94.9% of busy time in mixed steps (9 replies while a 338k prompt is read: 0.379; 7 + 338k: 0.241), 3.8%
  in decode-only steps. So D4's decode-only site is small in the benchmark; whether the same switch fires in the mixed
  steps (they hold 3M+ tokens) is not measured. The loop's coverage step plans that next: M1 at 9 + 338k, 7 + 338k,
  4 + 298k, 1 + 667k, 12 + 106k (0.875 of busy time), one engine start.

## M1 coverage on Inkling (job M1-cover-1): prediction, written 2026-12-03 21:17 PST (by `date`) before the run

Why: the bench lane's traffic shares of our Inkling release c16 load (fixedbench-inkling-2-mini-h200x1-1203, stream
accounting, d66ba9b82428, client side) put 94.9% of busy time in mixed steps (replies decoding while a long prompt is
read) and the server's counters 3,181 s of prompt reading against 306 s of decode in the hour; the profile's M1 (4
replies + a 100k read) is far from those regimes. The loop's coverage step (arc/overhead_loop.py coverage/cover_plan)
plans M1 at the five largest mixed keys, 0.875 of busy time; two more shapes give the replies a long history of their own
(reply_tokens, new in this branch) to see whether D4's host-idle switch (on at 19 x 100k, 1.9M tokens held; off at 1.0M)
fires in mixed steps. Saved as runs/profile-inkling2-mini-h200x1-1203/jobs/M1-cover-1.json: job C, only M1, setting
release, chunk 8,192, the benchmark's own requests (built before the lease), host sampled, one engine start on 1x H200,
lane priority, behind the sched lane's host-tier gate.

Basis for the step times: Inkling run 2's P2, one prompt read alone: 587 / 930 / 1,276 ms per 8,192-token step at depth
16k / 49k / 82k (about 420 ms + 10.5 ms per 1,000 tokens of depth). A mixed window times the read's first steps (up to 40,
less the settle step), so its median step is the step at about half the window's last depth.

| Shape (traffic key, share) | Prediction | Wrong if |
|---|---|---|
| fit, every shape | all 512-token-reply shapes run in full; M1@b9p338353r170000 (about 1.87M tokens held at the end of the read) and M1@b7p337976r200000 (about 1.74M) fit | fewer replies ran than asked, for any shape |
| M1@b9p338353 (mixed/9/338353, 0.379) | median mixed step 1.5-2.8 s (depth about 164k) | outside |
| M1@b7p337976 (mixed/7/337976, 0.241) | 1.5-2.8 s | outside |
| M1@b4p298411 (mixed/4/298411, 0.132) | 1.4-2.6 s (depth about 150k) | outside |
| M1@b1p666837 (mixed/1/666837, 0.102) | 1.5-2.8 s (the window ends at depth 327k of the 667k read) | outside |
| M1@b12p106060 (mixed/12/106060, 0.021) | 0.7-1.3 s (depth about 53k) | outside |
| every step's time against its depth (the window's step list is in order) | grows linearly with depth, 9-12 ms per 1,000 tokens, as P2 | slope outside 7-15 ms per 1,000 |
| host idle before the launch (H1), 512-token-reply shapes (under 1.0M held) | under 2 ms per step | 5 ms or more |
| host idle before the launch, long-reply shapes | 10 ms or more per step once 1.9M tokens are held (D4's switch, if it is about tokens held) | under 2 ms while 1.9M or more are held (then the switch is not about tokens held); not tested if the read ends below 1.9M |
| acceptance length in the mixed windows | 1.0 (no draft accepted while a prompt is read, as run 1's M1) | above 1.2 |

### M1 coverage, measured (written 2026-12-03 22:15 PST by `date`)

Job M1-cover-1 (app ap-SnUxVpPVilvOmULjhbDLAv, 1x H200, setting release, main's engine via lane-m1-cover 4ae3bf6c, the
benchmark's own requests from the prompt cache, host sampled); records runs/profile-inkling2-mini-h200x1-1203/profile/
M1-cover-1/ on lane-m1-cover. Read with arc/overhead_loop.py and the records' own step lists.

| Shape | Fit (asked / ran) | Median mixed step | Steps 1 / last | Host idle before the launch | Verdict |
|---|---|---|---|---|---|
| M1@b9p338353 | 9 / 9, 1 / 1 | 2,068.2 ms | 1,133.9 (a compile) / 3,763.3 ms | 22.05 ms (the first step's compile: compiler.py frames) | step inside 1.5-2.8 s |
| M1@b7p337976 | 7 / 7, 1 / 1 | 2,069.4 ms | 402.8 / 3,777.3 ms | 3.68 ms | inside |
| M1@b4p298411 | 4 / 4, 1 / 1 | 1,936.0 ms | 401.7 / 3,464.6 ms | 3.58 ms | inside 1.4-2.6 s |
| M1@b1p666837 | 1 / 1, 1 / 1 | 2,069.1 ms | 401.8 / 3,766.5 ms | 3.85 ms | inside |
| M1@b12p106060 | 12 / 12, 1 / 1 | 885.2 ms | 404.0 / 1,362.9 ms | 3.36 ms | inside 0.7-1.3 s |
| M1@b9p338353r170000 | 9 / 9, 1 / 1 | 2,033.3 ms | 255.5 / 3,738.4 ms | 3.32 ms | step inside; the switch not tested (at most 1.86M tokens held, under 1.9M) |
| M1@b7p337976r200000 | 7 / 7, 1 / 1 | 2,056.7 ms | 401.6 / 3,753.0 ms | 2.78 ms | the switch not tested (at most 1.73M held) |

- Step against depth: **10.6-10.8 ms more per 1,000 tokens of depth** for each 8,192-token step, the same for 1 to 12
  replies and for replies holding 512 or 170k-200k tokens (prediction 7-15: inside). A mixed step is the prompt chunk's
  attention at its depth; the replies add nothing measurable to it.
- Host idle before the launch with 512-token replies: 3.4-3.8 ms per step (predicted under 2 ms, wrong if 5 or more:
  outside the range, not wrong), from staging.py's host buffers; 0.2% of a 2 s step. The D4 switch did not fire at up to
  1.86M tokens held in mixed steps; it fired at 1.9M+ in decode (D4@b19), so if it is about tokens held its threshold is
  between 1.86M and 1.9M; not settled.
- Speculative decoding in the mixed windows: **no drafts at all** (spec_draft_tokens 0, spec_verify_rows 0; the step is
  a prefill graph pass) - each reply gets one token per mixed step of 0.4-3.8 s. With 94.9% of the benchmark's busy time
  in mixed steps, the replies decode one token per prompt chunk, which is the client's 543-914 ms chunk gaps.
- The loop's finding: in Inkling's benchmark traffic, the time is attention at depth in prompt chunks (v2's kernel work,
  release-farloop's far loop) and the scheduling of replies around long prompt reads (a chunk size or a decode-first
  policy: the v3/sched queue), not host overhead (0.2%).
- A gap in the profile phase: a mixed window's first counted step can still be a compile (M1@b9p338353: 1,133.9 ms after
  a 1,295 ms settle step); the one-off rule (3x the median) does not catch it in a window whose steps grow with depth.

## Collectives: transfer against waiting for the slowest rank (written 2026-12-03 22:35 PST by `date`)

The lead (from the v2 lane's DeepSeek ranking: #1 site moe_replicated_allreduce, and 60-65 ms of MoE all-to-all in a
4,096-token prompt chunk of about 140 ms "likely waiting on other ranks"): measure per rank how much of each collective is
transfer and how much is waiting, and what makes ranks uneven. arc/comm_skew.py does it from the recorder's raw per-rank
recordings, with no common clock: the rank that arrives last waits for nobody, so the shortest duration of an instance
over the ranks is its transfer and each rank's time above it is waiting (each process's profiler has its own time base:
on B-1 they disagree by about 140 us, as long as one all-reduce). The profile job now records it per window
(`comm_split`, multi-GPU windows) and the overhead loop ranks it as site H7 with levers L8 (even out the ranks' work:
expert placement or replication by measured routing), L9 (overlap the collective with compute), L10 (fused or one-shot
collectives where the transfer is latency-bound, under 50 us per call).

Measured on saved records, DeepSeek-V4.1-Flash frozen-1203 4x H200, B-1's D3 (32 users x 512, decode, window k 2, 40
steps; raw recordings from the arc-results volume):

| Collective | Calls per step | Transfer per step | Waiting per step, ranks 0-3 | Last to arrive (of 1,677) |
|---|---|---|---|---|
| ncclDevKernel_AllReduce_Sum_f32_RING_LL | 41.9 | 1.666 ms (40 us per call) | 2.72 / 3.33 / 2.63 / 2.83 ms | 441 / 358 / 486 / 392 |
| _k1_combine | 37.1 | 1.032 ms | 0.013-0.016 ms (not waiting: likely not a cross-rank wait) | - |

- 61-67% of the all-reduce time is waiting for the slowest rank; the last rank rotates (no persistent straggler), so the
  skew is per layer. The ranks' expert time per step (split's groups) is 11.69 / 12.37 / 12.34 / 12.26 ms; the waiting is
  about 5% of the 59.1 ms step. The transfer is 40 us per call: latency-bound, so L10 applies as well as L8 and L9.
- Not measured: tokens routed per expert per rank (the engine does not count them): the routing histogram is the
  measurement L8 needs first.

Prediction for the prompt and mixed steps (T-1C and P-2 when they run; raw recordings on the volume, read the same way),
before either runs:

| Number | Prediction | Wrong if |
|---|---|---|
| waiting share of the MoE collectives (all-to-all, all-reduce) in a 4,096-token chunk, the average rank | at least 50% (as decode's 61-67%) | under 30% |
| the last rank to arrive | rotates: no rank last in more than 50% of instances | one rank last in more than 70% (a persistent straggler: placement) |
| per-rank expert time in the chunk, max over min | at least 1.05 (4,096 tokens routed unevenly) | under 1.02 |
