# v0 runs through the product (branch lane-v0; launcher on :8461, ARC_HOME = this folder, GPU lease file shared with main)

## Inkling-2-Mini, 1x H200: prediction written before the run (2026-12-03 about 12:13)

Run spec: stage v0, AgentX official mode (3,600 s, the harness's default warm-up), 16 users, engine = the release engine's settings
(infra/launcher/inkling2_mini.json) with prefix caching off and speculative decoding off. Engine code: lane-v0, which carries the
release engine 0638c97. Weights: the preset's revision ed40e7da (the one its quality scores were measured on).

Basis: the 0638c97 engine read a 98,304-token prompt in 10.7 s and a 311,296-token prompt in 77.2 s on one H200; AgentX prompts
are mostly 100,000 to 210,000 tokens. With the prefix cache off every request reads its whole prompt, so the GPU is busy reading
prompts nearly all the time, and replies stall while it does. Low confidence: no run of this engine had both features off.

| Number | Prediction |
|---|---|
| Total tokens/s per GPU | 5,000 to 9,000 (almost all of it prompt tokens) |
| Output tokens/s per GPU | 20 to 80 |
| TTFT p50 / p90 | 20 to 120 s / 100 to 300 s |
| ITL p50 / p90 | 10 to 25 ms / 300 to 1,500 ms |
| Prefix cache hit rate | 0 (it is off) |
| Acceptance length | off |
| Requests finished in the hour | 100 to 300 |
| Requests failed | at most 1% (the harness's limit) |

Wrong if the start fails, if the engine reports prefix caching or a drafter on, or if any number falls outside its range.

## Interventions (every time a person or agent stepped in; target zero)

| # | When (Dec 3) | Run | What | Why |
|---|---|---|---|---|
| 1 | 12:00 | none yet | Merged the release engine 0638c97; the product offers Inkling on H200 only through its measured quality (deploy.models.QUALIFICATIONS, the half-point rule) | the product refused it (deploy/models.py:608); the merged branch's H200 line was proof-only |
| 2 | 12:10 | none yet | Stage v0 in the run spec; Inkling's settings file; ITL and the prefix cache hit rate in every point; ports for a second launcher | v0 did not exist in the product |
| 3 | 12:16 | none yet | When Resin can't run a model, the fit check names each missing part and the port lane gets it (arc/support.py) | the product said only "needs a port lane" |
| 4 | 12:20 | inkling-2-mini-h200x1-1203-121212 | Merged the crash traces (44d323b), made a failed start report its exit code, and resumed the run | its first engine start ended during graph capture with no error and no exit code |
| 5 | 12:24 | DeepSeek crash-trace start ds-proofc2 (infra/launcher/deepseek_smoke.py, commit 32dbc3e) | Stopped it 47 s after it took 4 GPUs, before the engine started | the DeepSeek profiler asked for those 4 GPUs 2 s later and has priority; its FAIL verdict file is marked "not a result" (state/gpu_smoke/ds-proofc2-1203-122336-stopped.json) |

## Starts that died or hung with no error (one reliability problem; the lead, 12:24)

| When | Start | What is known |
|---|---|---|
| 06:24 | DeepSeek proof B, first try | never finished loading in 43 minutes; cause unknown |
| 10:26 | DeepSeek proof C (Fix A, CP4) | rank 3 died with a segmentation fault during graph capture, 14 minutes in; no stack |
| 12:19 | Inkling v0, first start | the worker died about 2 minutes into graph capture; no Python error, no exit code recorded; the same code captured fine at 12:23 |

Every start from lane-v0 now writes each rank's Python stack on a crash (44d323b) and its exit code (179d1ef). If one recurs, the
trace decides the cause.

## Test 1 of hypothesis 1 (prediction written before the run, 2026-12-03 about 12:33)

Hypothesis 1: the load watch's periodic all-thread dump (faulthandler.dump_traceback_later, a C thread reading other threads'
Python frames without the GIL) crashes a start. CPU check on this workstation (Python 3.11.8): dumps every 1 ms crashed 3 of 3
processes, dumps off survived 3 of 3; dumps every 1 s crashed 4 of 4 within 2 to 6 s.

Job: infra/bench/capture_crash_worker.py through infra/bench/ispeed_app.py, one H200, two fresh processes one after the other,
each loading Inkling-2-Mini and capturing its graphs with the v0 run's settings (drafter off):
- A: the old method, a dump every 0.5 s through load and capture (about 200 dumps).
- B: the new load watch (a Python thread under the GIL), a sample every 0.5 s.

Prediction: A ends with a segmentation fault (exit -11) before its capture finishes; B finishes its capture. Hypothesis 1 is
wrong for this engine if A survives its whole start. If B crashes, the fix is not enough.

### Test 1 result (ispeed-ours-plan_crash1-1203-123211, 12:32 to 12:37)

| Process | Method | Result |
|---|---|---|
| A | the old method, a dump every 0.5 s | **exit -11 after 16 s**, during the load, no output |
| B | the new load watch, a sample every 0.5 s | loaded in 30.4 s, captured in 242.5 s, 517 samples, exit 0 |

The prediction held: hypothesis 1 is confirmed for this engine. On Modal CPU with Python 3.12.10, the old method crashed 9 of 9
churn runs (exit -11) and the sampler survived 3 of 3. The fix is 556235b (branch lane-loadwatch-fix, on main 1d44e0b), merged here.
Not explained by it: proof B's first try (06:24), which hung for 43 minutes before the load watch existed.

Proof B's first try (06:24, a 43-minute hang in "loading", before the load watch existed) stays open. Its test: the load watch's
read-GB counter on the next long load shows whether the weight read stalls.

## DeepSeek proof C again, with the fix (prediction written before the start, 2026-12-03 about 12:41)

Start: infra/launcher/deepseek_smoke.py --label ds-proofc3 --layout CP4 --chunk 4096 --full --users 16, from branch
lane-ds-proofc-fixed 8b43cc7 (proof C's test branch 32dbc3e: setting frozen-1203-a with Fix A, crash traces; plus the load-watch fix).
Four H200, taken only when the profiler has been idle for 10 minutes.

Prediction: the start loads (about 6 minutes), captures, serves the short 16-user load and passes every check of the smoke
verdict. Confidence: medium; Fix A itself has never started in the product's job. Wrong if it fails: then the crash trace (now
on) names where; a death with no trace would point back at the start's other threads.

## Qwen3-30B-A3B-Instruct-2507, 1x H200: the "cannot run" path (prediction written before the run, 2026-12-03 about 12:46)

Run spec: stage v0, AgentX official mode, 16 users, budget $25, timeline 4 h, lane agents as the product picks them. lane-v0 at this
commit (main 440083e merged in).

Prediction, phase by phase:
- Feasibility: fits (61 GB of BF16 weights on 141 GB) and says Resin can't run it. Missing: the model family qwen3_moe; a mixture
  of experts with 128 experts, 8 per token, BF16 weights. Only on another GPU: BF16 weights (gemma4-e2b, A100). Available: GQA
  attention and kernels for SM90.
- Weights: 61 GB fetched into the cache volume (a first download; tens of minutes at most).
- Reference: vLLM serves it on one H200; oracle and GSM8K accuracy, about 15 to 30 minutes.
- Engine: the product staffs a port lane (a headless Claude Code agent) with the list above as its brief. I expect it NOT to
  produce a port that passes its gate within the run's 4 hours: a new model family needs a runner, weight loading, a BF16 MoE path
  and graph capture. How far it gets (files written, tests, gate attempts) is the measurement.
Wrong if the fit check names a different missing list, or if the port passes its gate (then better than predicted).

The interventions are also in each run's own ledger (stream `control`, kind `operator_intervention`, appended 12:51): Inkling 4
records of which control#7's note withdraws the third (it was after launch and does not act on that run), so 3; Qwen 3, all before
launch. `decisions` is written only by the orchestrator: any other writer there halts the run as tampering (arc/anchor.py).

## Inkling v0, first run (12:12 to 13:59): no measurement

The harness's official warm-up (177 requests, each reading its whole prompt with the prefix cache off) had 81 of 177 back after
4,951 s; the load was cut at 5,700 s (load_overran, harness exit -15), 0 measured requests. My prediction (100 to 300 requests) was
wrong: the measured hour never started. The product's warm-up allowance (15 minutes, an assumption) is now measured (3d5ab3d).

## Inkling v0, second run: prefix cache on, drafter off (prediction written before the run, 2026-12-03 about 14:14)

Label: v0 metrics: prefix cache on (the harness's warm-up cannot finish without it), drafter off. Spec: stage v0, v0_on
[prefix_cache], AgentX official, 16 users; engine = the release settings with prefix_cache true, draft_tokens 0. The job's load
allowance is 185 minutes (the warm-up measured above, x1.5, capped at 180), so the job may run about 4.8 hours.

| Number | Prediction |
|---|---|
| Warm-up | finishes in 10 to 40 minutes |
| Total tokens/s per GPU | 4,000 to 9,000 (cached prompt tokens count) |
| Output tokens/s per GPU | 30 to 90 |
| TTFT p50 / p90 | 0.5 to 5 s / 30 to 150 s |
| ITL p50 / p90 | 8 to 20 ms / 100 to 800 ms |
| Interactivity p50 / p90 | 50 to 120 / 1.5 to 10 tokens/s |
| Prefix cache hit rate | 0.70 to 0.95 |
| Acceptance length | off (drafter off) |
| Requests finished / failed | 150 to 500 / at most 1% |

Low confidence: no run of this engine had the drafter off with the prefix cache on. Wrong if the warm-up does not finish, if the
engine reports a drafter, or if a number falls outside its range.

Proof C again (ds-proofc3): its waiter (waiting since 12:40:26) was stopped at 2026-12-03 14:11:04 on the lead's order, before it
took any GPU. The next free 4 GPUs go first to the benchmark agent's vLLM DeepSeek c16, then to the v2 agent's reference and gate
jobs; proof C follows, and restarts only when the lead says so.

## GPU priority (the lead, 2026-12-03 14:46)

At 14:41 both runs from this launcher (low priority by the old default) yielded their GPUs to lane-profile-ncu-probe3a, and
Qwen's gate yielded again at 14:45 to lane-profile-ncu-probe3b; each restart begins its measurement from zero.
- Intervention: both runs set to priority lane through the launcher at 14:45:51 (their control streams, priority_set and
  operator_intervention).
- Intervention (product, this branch): a run launched from either API starts at lane priority unless its spec asks for low
  (RunSpec.priority), and no job of the orchestrator is preempted once its own log shows its scored part has started
  (SCORED_STARTED: an engine's fidelity, accuracy, profiling or serving; the reference's or the bar's server up). Only the
  run's own stop through the launcher, its budget and its timeline end such a job. Lane agents' GPU jobs keep the old rule
  (they yield only at low priority). Tests: arc/tests/test_job_end.py (339 pass).

## Inkling v0, second run's end and its re-run (2026-12-03, 17:51 to 18:0x)

Run inkling-2-mini-h200x1-1203-140817 lost its engine job to the 16:46:29 OOM kill (the whole terminal tab, orchestrator
included). Its engine job had run with the prefix cache **off**: spec.json has no v0_on (a launcher older than 3d5ab3d
wrote it), so this doc's "v0_on [prefix_cache]" above did not reach the run. Resumed through arc.launcher.resume on
lane-v0-next (stage v0 always keeps the prefix cache on), the app refused the engine job twice, each recorded in the run's
phases stream: at 17:51:54 on budget (the warm-up allowance, 180 minutes, came from run 121212's cache-off warm-up; fixed
in e008a9f), at 17:58:15 on timeline (the job needs 150 minutes, the run's 6 h left 130). The spec never changes, so the
lead ordered a re-run: the same spec with timeline 10 h, budget $80, GPU priority low, origin.parent = 140817.

Prediction for the re-run: the second run's table above, unchanged (prefix cache on, drafter off, AgentX official, 16
users, the release settings otherwise). Its warm-up allowance is the 15-minute assumption (no cache-on official warm-up
measured): if the warm-up runs past it, the load is cut and says so.
