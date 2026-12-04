# Inkling-2-Mini through v0.5 and v1, run by the app

Written by the Inkling stages agent, 2026-12-03, before any GPU job. Owner's specification: docs/researcher_spec.md (it
wins). Branch lane-inkling-stages = main 09786b0 + lane-v0 e5779d5 + lane-v05 42f01fa + lane-profile-phase 3359b17.
Model: thinkingmachines/Inkling-2-Mini, revision ed40e7da625f594fc9c4990f5f66be24873c22d7, on 1x H200.

Every number below is **measured** (file, commit, settings) or **calculated** (function and inputs). Predictions are in
their own section, each with what proves it wrong.

## The model, as the app must see it

From the checkpoint's config.json (HF cache, revision ed40e7da) and the engine's code.

| Part | Value | Source |
|---|---|---|
| Layers | 24 stored, 48 visits per step: layers 6 to 17 run 3 times (loop_config core 6-18, 3 passes, gate rank 64) | config text_config.loop_config |
| Attention | global layers 5, 11, 17, 23 = **8 global visits** (5 and 23 once, 11 and 17 three times); the other 20 layers are local (window 1,024) = **40 local visits**. 24 query heads, 8 KV heads of 128, relative bias (d_rel 16, extent 1,024), sink and channel gate | config local_layer_ids, sliding_window_size, num_*_heads |
| KV cache | BF16, 4,096 bytes per token per visit. Reads per decode step: global visits read every token, local visits read 1,024. **Held per request (engine): a local layer keeps window + chunk - 1 = 9,215 tokens**, not 1,024 | resin_models_cuda/inkling2/cache.py layout() (lines 158-169) |
| MoE | 128 experts, 8 per token, no shared expert, intermediate 1,152, hidden 2,304; 7,962,624 parameters per expert | config; arc/planner/fixtures/inkling_weights.json |
| Expert dtype | NVFP4 in layers 0-19 (573 MB per layer), MXFP8 in layers 20-23 (1,051 MB per layer). On H200 they run as Humming W4A16 / W8A16 (BF16 multiplies) | weights fixture; inkling2/README.md (Hopper: humming) |
| Everything else | BF16: attention, dense projections, loop controllers, short convolution (4 taps), recurrent state, head (201,024 x 2,304) | config torch_dtype; README |
| Drafter | DSpark, 3 layers (1 global, 2 local), 8-position block: 7 drafts + 1 bonus; BF16, 636 MB; its own KV cache | config mtp_config; models.py inkling2-mini draft_tokens 7 |
| Weights held | 20.16 GB (calculated from tensor headers; the fetch measured 20.19 GB) | fixture; v0 run's weights phase |
| Engine setting | `release`: context 1,048,576, max batch 32, chunk 8,192, gmu 0.9, drafts 7, prefix cache on; gate passed (QUALIFICATIONS, 4 benchmarks) | infra/launcher/inkling2_mini.json; deploy/models.py |

## v0.5 for Inkling: what the app has, and what is missing

The app's plan phase runs `arc/planner/parallelism.py` (lane-v05) and writes `artifacts/parallelism.json`. The hardware
phase reuses the knowledge base when it holds a complete, fresh measurement: for 1x H200 it does (hw/h200/*, 2026-12-03:
HBM read 4.36 TB/s, BF16 777.7 TFLOP/s, FP8 1,417 TFLOP/s; FP4 not runnable on H200). No GPU job is needed for v0.5 on one GPU.

Missing or wrong, found by reading the code (each fixed on this branch, each an intervention):

| # | What | Effect for Inkling | Where |
|---|---|---|---|
| 1 | No `v0.5` stage: a run is `full` or `v0` | the app can't run v0.5 alone | arc/spec.py |
| 2 | `engine()` says "the product refuses Inkling on H200" from a hand-kept line | false since lane-v0's quality gate (QUALIFICATIONS): the 1-GPU row said "no" | parallelism.py engine() |
| 3 | Weights counted once per **visit** (48), not per stored layer (24) | 35.34 GB instead of 20.16 GB per GPU | parallelism.py fit() |
| 4 | Cache held per request: the planner counts 1,024 tokens per local visit and no drafter cache | engine holds 5.27 GB per user at 100k (calculated), planner said 3.45 GB | fit(); cache.py |
| 5 | Prefill chunk 4,096 for every model | Inkling reads 8,192 per step; the whole-prompt memory bound used twice the weight reads | step() |
| 6 | Whole-prompt bounds only, at 8k, 100k, 1M | v1's prompt windows are ONE step at some depth: there is no bound to compare them with | step() |
| 7 | No bound for a mixed step (replies + a prompt chunk), for 4 users, or for the batch that actually fits | M1, P3, D4 have no limit | - |
| 8 | One memory number per step | v1 can't hold each kernel group to its own part (experts vs dense weights vs cache) | step() |
| 9 | The report has no v0.5 section | the table is in artifacts/ but the run's report doesn't show it | orchestrator p_report |

Fixes 2-8 are in `arc/planner/parallelism.py`: `fit()` counts stored layers and the engine's own cache (`Work.stored`,
`Work.cache`, `inkling_cache()`), `step()` uses the model's chunk (`Work.chunk`), `engine()` asks the registry, and
`one_step()` gives the bounds of one step of any shape, split into parts. `one_step(users=u, ctx=c)` equals
`step("decode", u, c)` exactly (checked for Inkling and DeepSeek CP4 x EP4); the 13 chunk steps of a 100k prompt add up to
the whole-prompt bound (compute 1,486.7 ms both; memory 102.3 vs 101.7 ms).

### v0.5's bound for each v1 scenario (calculated: `one_step`, 1x H200, measured HBM 4.36 TB/s, BF16 777.7, FP8 1,417)

| Scenario | Shape | Bound | Binds | Parts (ms) |
|---|---|---|---|---|
| D1 | 1 user, 512 tokens | **3.70 ms** | memory | experts 2.66, dense 0.64, head+drafter 0.36, cache 0.04 |
| D2 | 1 user, 100,000 tokens | 4.45 ms | memory | experts 2.66, cache 0.79, dense 0.64, head+drafter 0.36 |
| D3-16 | 16 users, 512 tokens | **8.42 ms** | memory | experts 6.75, cache 0.68, dense 0.64, head+drafter 0.36 |
| D3 | 32 users, 512 | 9.10 ms | memory | experts 6.75, cache 1.35 |
| D4 | n users at 100,000 (n = what fits; 18 by the planner, the engine decides at run time) | 21.97 ms at 18, 23.55 at 20, 33.03 at 32 | memory | cache 14.2 at 18, experts 6.75 |
| P1 | one 512-token prompt | 7.64 ms | memory | experts 6.75 (all 128 touched); compute 4.39 |
| P2 | one 8,192 chunk at depth 16k / 49k / 82k | 91.2 / 125.2 / 159.1 ms | compute | dense 29.4, experts 35.4 (at the FP8 peak), attention 26.5 / 60.4 / 94.4 |
| P3 | one 8,192 chunk of the 2nd of 4 prompts (depth ~97k) | 174.3 ms | compute | attention 109.6 |
| M1 | 4 replies + one 8,192 chunk, averaged over the read | 114.7 ms (74.6 at depth 0 to 167.9 at 98k) | compute | |
| Q1 | 64 requests of 512 tokens, 32 at a time | no window; TTFT only | - | - |
| Whole 100k prompt | 13 chunks | 1.49 s | compute | |

Bounds assume uniform expert picks, and the experts' multiplies at the FP8 peak (H200 runs them in BF16 today: the BF16
peak would raise P2's expert part from 35.4 to 64.4 ms; a bound stays a bound with the faster rate).

## v1 for Inkling: what the app has, and what is missing

The profile job (lane-profile-phase) starts the engine once, runs scenarios, records every kernel with its own recorder
(torch profiler, CUPTI), and optionally runs under nsys or ncu. It has run on DeepSeek only, by hand from job files.

| # | What | Effect for Inkling | Where |
|---|---|---|---|
| 1 | No `profile` phase and no `v1` stage: jobs run by hand | not "run by the app" | arc/spec.py, orchestrator |
| 2 | Kernel groups are DeepSeek's | Inkling's own kernels (`_attn_res`, `_rel_attention_kernel`, `_conv`, `_controller_*`, `_attention_prologue`, `_route_experts`, `_activate_routes`, `_combine_routes`, `_align_small`, `_rnn_*`, `_corrected_logits`, `_store_kv`) fall into "other": coverage far below 98% (names from runs/bench-1203/ispeed-ours-after-1203-033224.json, commit 96bf4ea) | arc/profile_groups.json |
| 3 | ncu's kernel filter is DeepSeek's regex | ncu would profile Humming and nvjet only | resin_app.NCU_KERNELS |
| 4 | Prompt windows assume chunk 4,096 unless the job file sets it | Inkling's P2 read is 13 steps; windows planned at steps 4, 12, 20 of "25": two never happen | job_profile, profile_worker |
| 5 | D4 asks for max batch (32) at 100,000 tokens | 32 do not fit (5.27 GB each, calculated): the scenario waits its whole time limit and records nothing | profile_worker |
| 6 | Engine counters read nothing (`getattr(EngineMetrics, "spec_verify_rows")`: the numbers are in `snapshot.runner`) | no acceptance length per window (DeepSeek records show `counters: {}`) | profile_worker._counters |
| 7 | A prompt window is compared with the whole-prompt row (`prefill/100000`) | a 0.9 s step against a 1.49 s whole-prompt bound shows nothing lost | profile_phase.window_limits |
| 8 | Ranking by family only (memory / network / none) | can't say whether experts or dense multiplies lose the time | compare_with_limit |
| 9 | M1's window is 40 steps; the prompt read is ~13 | the window mixes mixed steps with plain decode | profile_worker |
| 10 | No scenario at 16 users (the fixed benchmark's load for v0; 17.6 ms measured) | | scenarios() |
| 11 | The report has no v1 section | | p_report |

### The jobs (1 GPU each, one engine start per job, all from saved params written by the app)

| Job | Scenarios | Tool |
|---|---|---|
| A | D1, D2, D3-16, D3, D4 | our recorder (torch profiler) + engine counters |
| B | P1, P2 (3 windows), P3 | our recorder |
| C | M1, Q1, T1 (= D1 again, model's own dtype) | our recorder |
| D-nsys | D1 | nsys (the profile agent's template, runs/profile-inkling2-mini-h200x1-1203/jobs/D-nsys-1.json) |
| D-ncu | D1 | ncu on the 5 kernels with the most time in job A's D1 |

Each job: engine start about 2.5 to 7 minutes (v0 run: ready in 138.9 s; test 1: capture 242.5 s), D4's prompt reading up to
about 5 minutes. Under 30 minutes each, about $1.50 each at $4.99/h.

## Predictions, written before any run

| Scenario | Prediction | Wrong if |
|---|---|---|
| D1 (1 user, 512) | driver's step (median) 7.5 to 9.0 ms; GPU busy 7.2 to 8.7 ms; gaps below 0.6 ms per step. Basis: 8.13 and 8.15 ms measured (runs/bench-1203/speed-inkling-ours-c16-1203-043047.json and -075235.json, commits c95eb88 and 7ffb099, drafts 7, median wall per engine.step()) | step outside 7.0 to 9.5 ms |
| D1 groups | Humming experts 2.6 to 3.6 ms (bound part 2.66); dense multiplies (nvjet/cuBLAS) 1.8 to 2.8 ms (bound part 0.64 + head/drafter 0.36); zero-bound work (attention residual, convolution, loop controllers, routing, norms) 2.0 to 2.8 ms. Rank by lost ms: zero-bound work first, dense multiplies second, experts third. Basis: the eager profile at batch 1 (ispeed-ours-after-1203-033224.json, commit 96bf4ea, graphs off): Humming 3.0+, nvjet 2.3, `_attn_res` 0.51, `_rel_attention` 0.36 | experts lose more than dense multiplies at D1 |
| D3-16 (16 users, 512) | step 16.0 to 19.5 ms (17.65 and 17.67 ms measured, same files); experts 9 to 13 ms against their 6.75 ms part: experts first by lost ms | step outside 15 to 20 ms, or another group loses more than experts |
| D3 (32 users) | step 22 to 32 ms | outside 18 to 36 ms |
| D2 (1 user, 100k) | step 8.5 to 11 ms: attention grows 0.6 to 2.5 ms over D1 | step below D1's or above 12 ms |
| D4 | the engine fits 16 to 22 users at 100,000 tokens; step 35 to 70 ms; attention (cache reads) first by lost ms | fewer than 14 or more than 24 fit |
| P1 | 10 to 40 ms per step | |
| P2 | 0.35 to 1.0 s per chunk step, growing with depth (one 8,192 chunk measured at 408 ms at depth 0, -075235.json; a 98,304-token prompt read in 10.7 s, docs/v0_runs.md) | the deepest window is not slower than the first |
| M1 | the 4 replies wait the whole chunk step: median step of the window at least 300 ms | below 100 ms (then prompt chunks are split or overlapped with decode) |
| Q1 | TTFT p50 0.3 to 2 s; max 1 to 5 s | |
| Acceptance | tokens per step 1.3 to 6 per user (the prompt is repeated English text; 1.35 at batch 1 in -075235.json on chat prompts) | not recorded (fix 6 failed) |

## Hypotheses (separate from the predictions), each with its test

| Hypothesis | Test |
|---|---|
| The prompt-reading gap (measured 408 ms per chunk vs a 64.7-74.6 ms bound) is in attention at depth, not in the experts | P2's three windows: attention's share grows with depth, the experts' stays flat |
| The experts lose most at 16+ users because Humming's W4A16 tiles are compute-limited at 128+ rows | D-ncu on D3-16: Humming's achieved DRAM bandwidth below 50% of 4.36 TB/s with SM busy above 70% |
| `_attn_res` (0.51 ms at batch 1, eager) is a fixed cost that does not grow with batch | its ms per step in D1 vs D3-16 within 30% |

## Interventions

Every change to the app on this branch is recorded in the run's ledger (stream `control`, kind `operator_intervention`:
who, at, commit, what, why), as `arc/runs.py interventions()` reads it. Changes made before a run is created are recorded in
its ledger as "before launch". The target after launch is zero.

## Runs through the app

| Run | Stage | Started | Result | Interventions after launch |
|---|---|---|---|---|
| inkling-2-mini-h200x1-1203-143224 | v0.5 | 14:32:24 | stage done in 2 s (no GPU: the KB's measured 1x H200 profile reused); report still had the full run's loop sections | 0 (one operator_note corrects three hand-written at-times of its before-launch records) |
| inkling-2-mini-h200x1-1203-143709 | v0.5 | 14:37:09 | "stage v0.5 done", 2 s | 0 |
| inkling-2-mini-h200x1-1203-143709-2 | v1 | 14:37:09 | "stage v1 done" at 15:11:04; jobs A, B, C, D-nsys left records (12 scenarios); D-ncu held; $2.36 | 1: GPU priority set to lane at 14:46:06 (control#7, account control#8), after job A yielded its GPU twice to the profiler's probes |
| inkling-2-mini-h200x1-1203-151156 | v1 (run 2) | 15:11:56 | running | |

All runs live in this worktree's runs/ (ARC_HOME = this worktree). Before-launch interventions are in each run's control stream
(runs/specs/interventions_before_launch.py writes them; each at-time is its commit's own time).

## v1 run 1: measured against the predictions written above

Run inkling-2-mini-h200x1-1203-143709-2; records runs/<run>/profile/<job>/<scenario>.json; apps: A ap-TC6EZC05pudHsyx1j9ZBtg,
B ap-VfeKCedmKCrv6l2P8DdFLh, C ap-UxnLQBAPAdH4xIFm7WZaUf, D-nsys ap-ZoCDyg1HizBAcmJ1ExWxRg. Code lane-inkling-stages 7bbf245
(engine 0638c97 through lane-v0), setting `release` (chunk 8,192, max batch 32, 7 drafts, prefix cache on, overlap on), 1x H200,
the profile job's synthetic prompts (repeated English text). Bounds: v0.5's one_step for the shape that ran (calculated).

| Scenario | Driver step (median) | GPU busy | Bound | Predicted | Verdict |
|---|---|---|---|---|---|
| D1 | 8.79 ms | 8.28 ms | 3.70 ms | 7.5-9.0 ms | inside |
| D2 | 10.09 ms | 9.58 ms | 4.45 ms | 8.5-11 ms | inside |
| D3-16 | 18.11 ms | 17.39 ms | 8.42 ms | 16.0-19.5 ms | inside |
| D3 (32 users) | 28.76 ms | 26.82 ms | 9.10 ms | 22-32 ms | inside |
| D4 | 71.71 ms at 19 users (19 of 32 fit: 4,103 cache parents needed, 2,545 free) | 48.71 ms | 22.76 ms at 19 | 16-22 fit; step 35-70 ms | fit inside; **step outside the range** (above) |
| P1 | 31.79 ms | 26.79 ms | 7.64 ms | 10-40 ms | inside |
| P2 at depth 16k / 49k / 82k | 583.5 / 930.6 / 1,276.4 ms | 571.9 / 918.0 / 1,265.1 | 91.2 / 125.2 / 159.1 ms | 0.35-1.0 s, growing | two inside; **the deepest outside** (above 1.0 s), not past its wrong-if |
| P3 | 880.6 ms | 837.5 ms | 71.1 ms (counts only one prompt's rows: loose) | - | - |
| M1 | 927.1 ms (13 mixed steps) | 805.6 ms | 114.4 ms (4 replies + the read) | at least 300 ms | inside |
| Q1 | TTFT p50 1.63 s, p90 1.86 s, max 2.20 s (64 requests, 32 at once) | - | - | p50 0.3-2 s, max 1-5 s | inside |
| T1 (= D1, job C) | 8.68 ms | 8.27 ms | 3.70 ms | - | D1 again: -1.3% |
| D1 under nsys | not timed by the driver | 8.33 ms | 3.70 ms | - | recorder and nsys within 1% |

Group predictions at D1: experts 3.27 ms (predicted 2.6-3.6), dense multiplies 2.24 (1.8-2.8), zero-bound kernels about 2.4
(2.0-2.8): inside; the order (zero-bound, dense, experts) held. D3-16: experts 9.25 ms (predicted 9-13): inside, and the single
group that loses most (2.50 ms over its 6.75 ms part). D2: attention +1.54 ms over D1 (predicted +0.6 to 2.5): inside.

Not predicted: D4 leaves the GPU idle about 22.7 ms in every step (largest gaps 21.7-22.6 ms, one per step): 32% of the step is
host time at 19 users x 100k. Acceptance during M1's mixed steps is 1.0 (no draft accepted while a prompt is read).

Hypotheses: prompt reading is attention at depth, not experts: **confirmed** (attention 316 -> 662 -> 1,009 ms per step at depth
16k -> 49k -> 82k, 11-12x its compute part; experts flat at 104 ms). `_attn_res` is a fixed cost: holds (0.51 -> 0.58 ms at 16
users, +15%).

Not valid in run 1: the "most lost" ranking. The name groups don't know Inkling's kernels (coverage 15-82%, under the 98% check),
so attention is counted as zero-bound work. Run 2 measures each kernel's kind (ncu) and joins it by name; the ranking is called
valid only then. Acceptance lengths (4.7-7.2) come from repeated English text and are far above real traffic (1.35 at 1 user on
chat prompts); step times do not depend on them (every step verifies 8 rows).

## v1 run 2 (inkling-2-mini-h200x1-1203-151156): repeat, measured kinds, and what stopped it

Code lane-inkling-stages 77f43e2 (with the profile agent's c173a53: settle step, fits by role, per-name times, sites, host
sampling and idle split, ncu one-pass). Same setting and prompts as run 1. Started 15:11:56, "stage v1 done" 16:05:15.

| Scenario | Run 1 | Run 2 | Difference |
|---|---|---|---|
| D1 | 8.79 ms | 8.83 ms | +0.4% |
| D2 | 10.09 | 10.10 | +0.1% |
| D3-16 | 18.11 | 18.16 | +0.3% |
| D3 (32 users) | 28.76 | 28.53 | -0.8% |
| D4 (19 users fit, both runs) | 71.71 | 68.47 | -4.5% |
| P2 at 16k / 49k / 82k | 583.5 / 930.6 / 1,276.4 | 587.0 / 929.8 / 1,275.5 | under 1% |
| M1 | 927.1 | 927.1 | 0% |
| Q1 TTFT p50 / p90 / max | 1.63 / 1.86 / 2.20 s | 1.65 / 1.89 / 2.24 s | |

D-ncu-metrics (ap-UUAr3ZL2lNtomJEjzbZZyC) measured 89 kernel names (time, DRAM bytes, tensor instructions) but reached the
job's 30-minute limit after about 1.5 of its 3 steps, so it left no scenario record and the phase stopped there (ncu-tensor
and the D4 drill-down did not run). KB finding tool/ncu/one-pass-window-time-h200; fixed in f578697. Measured per launch
(KB inkling2/h200/decode-kernel-bandwidth-1user): Humming NVFP4 w13 2.00 TB/s (46% of 4.36), w2 1.59 (36%); Humming MXFP8 w13
3.28 (75%), w2 2.89 (66%); the vocabulary-head GEMM 4.29 (98%).

Rerank (python -m arc.profile_rerank, no GPU, fa874c2; runs/<run>/artifacts/profile_rerank.json): no window valid yet. Kernels
with no measured kind: D1 3.2%, D2 2.9%, D4 9.4%, D3 and D3-16 17%, P1 23%, P2 7-15%, M1 9.9% of kernel time (the rule asks
under 2%). The first pass had 15-80%: the recorder and ncu spell template arguments differently (0u/false against 0/0), and
32-user steps run Humming tiles ncu's 1-user window never ran; both joined now (canonical names; an instantiation takes its
function's kind only when every measured one agrees). The rest is coverage, which run 3 closes (ncu on 1 decode step and on
the prompt-reading kernels still unmeasured).

Open: a single long step remains in decode windows after the settle step (D1 152.8 ms, T1 246.9 ms; run 2's D1 idle split
puts it before a launch, on the host). Hypothesis: a periodic host task (garbage collection, a cache checkpoint or the
recorder's own thread). Test: the host sampler (host_sampling) on D1 over 200 steps names the frames inside that gap.
