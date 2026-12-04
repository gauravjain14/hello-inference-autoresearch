# release-turns and release-farloop: their quality gates, predicted before either runs

The lead, 2026-12-03 16:35, after release-combined failed (60 vs 61 on the 68 long prompts, docs/inkling_combined.md): gate
release-turns (decode turns 4 + far loop, short prompts first off), then release-farloop (far loop only), each once on its
exact commit, each bench session ending with the HTTP check (the engine it measured, served by the product's server).

Commands, one variant at a time on one GPU, after the release quality chain has its GPU:

    runs/bench-combined/run_gate_variant.sh release-turns
    runs/bench-combined/run_gate_variant.sh release-farloop

## Luck, said up front

With 68 long prompts one question is 1.47 points, so the 0.5-point rule decides on single questions there. Three variants
are gated in turn (release-combined, release-turns, release-farloop), so the chance that one of them passes by luck alone
rises with each one gated. Earlier engines on the same 68: 58 (far loop off), 61 (far loop on), 62 (everything off), 64
(release); vLLM 61; release-combined 60. Pass needs 61 or more.

## Predictions

| Benchmark | vLLM | release-turns | release-farloop | Wrong if (either) |
|---|---|---|---|---|
| GSM8K (1,319) | 1,270 | 1,264-1,285 | 1,264-1,285 | below 1,260 or above 1,290 |
| MATH-500 | 478 | 472-486 | 472-486 | below 468 |
| HumanEval at 32k (164) | 153 | 151-160 | 151-160 | below 149 |
| 68 long prompts | 61 | 58-64 | 59-65 | outside 56-66 |
| HTTP check at each session's end | | served, 200 with an answer | served (natively) | any session's check fails |

Basis: release-combined's three passing benchmarks moved by at most a few questions from the release's; short-first only
reorders prompt reading, so its removal should not move scores beyond question-level noise; the far loop changes attention's
rounding (lane-inkling-next measured 61 with it on, 58 off, on one engine). Whether either passes the long prompts is close
to a coin flip at the line: I do not predict pass or fail there.

## release-turns: the gate's result (one run each, commit 33e1117c, 2026-12-03 17:31-18:01)

Engine read back: decode turns [4, true], RESIN_INKLING_FAR_LOOP=1, RESIN_STACK_SHORT_FIRST unset. Every session ended with
the HTTP check: 200, answer "5", served through LocalHttpCoordinator. Records in runs/bench-combined/.

| Benchmark | vLLM | release-turns | Points | Gate | Prediction | Verdict |
|---|---|---|---|---|---|---|
| GSM8K | 1,270 | 1,274 (96.59%) | +0.30 | pass | 1,264-1,285 | inside |
| MATH-500 | 478 | 481 (96.2%) | +0.6 | pass | 472-486 | inside |
| HumanEval at 32k | 153 | 157 (95.73%) | +2.44 | pass | 151-160 | inside |
| 68 long prompts | 61 | 59 (86.76%, 8 cut off) | -2.94 | **FAIL** | 58-64 | inside |
| HTTP check, each session | | 200 with an answer | | | served, 200 | inside |

Sessions: inkling-ours-release-turns-1203-173123 (ap-wY6l6jGhlNVmJBdEsUVxKt), he32-ours-release-turns-1203-174325
(ap-PsUb2yJTjwtUUtK3nKTDUw), trace-ours-release-turns-1203-174933 (ap-cXdIqIQLVDp6Hqa417sPwE); graded
graded-inkling-1203-174334, -174937, -180132.

### Why turning short-first off left GSM8K and MATH-500 unchanged (the lead asked after the first session)

Compared reply by reply with release-combined (short-first on, otherwise the same): GSM8K 0 of 1,319 replies differ; MATH-500
28 of 500 differ in length and 6 in correctness (3 each way, so the same 481); HumanEval-32k 34 of 164 differ in length, 4 in
correctness (2 each way); long prompts 65 of 68 differ in length, 9 in correctness (5 lost, 4 gained). The session was fresh
(its own app and out folder, its own timings: GSM8K 184.6 s against 188.9 s).

- The bench worker (infra/bench/inkling_worker.py) submits a whole benchmark at once and steps the engine itself. Short-first
  (engine.rs `selected_cohort`) only reorders the cohort already admitted, in a step that is all prompt reading. GSM8K
  prompts average 95 tokens (124,890 over 1,319): 64 of them (about 6,100 tokens) fit in one 8,192-token step, so every
  admitted prompt is read in the same step whatever the order. MATH-500 is the same (112 tokens on average). So short-first
  is a no-op on those two in this harness. HumanEval (205 tokens on average, 64 of them about 13,100) and the long prompts
  (about 13 steps of 8,192 each) are where it changes the order.
- The engine is not batch-invariant: inkling2/attention_sm90.py `decode_splits` sets the KV split count from the number of
  requests in the step, so a long sequence's attention sums in another order when its batch changes. And replies vary with
  nothing changed: engine b49eb730 ran the same plan twice (runs/bench-1203/inkling-ours-1203-163107 and -172707): GSM8K
  711,839 tokens both times, MATH-500 998,488 against 990,651. GSM8K's short replies repeat exactly for one engine
  configuration, and change when the schedule does: 729,240 tokens with decode turns and the far loop (4360786,
  release-combined, release-turns), 708,108 with the far loop alone (release-farloop), 711,839 with neither (d3c9917,
  b49eb730 twice). (I first told the lead release-farloop would give 729,240 tokens, reading that number as the far loop's
  alone; it was wrong: all three sessions behind it also had decode turns.)
- So the long prompts were never expected to repeat 60: they move with the schedule and between runs. 59 and 60 (and 58-64
  on earlier engines) are draws from that spread, a question or two either side of vLLM's 61.

## release-farloop: the gate's result (one run each, commit 33e1117c, 2026-12-03 18:01-18:34)

Engine read back: no decode turns, RESIN_INKLING_FAR_LOOP=1, RESIN_STACK_SHORT_FIRST unset. Every session ended with the HTTP
check: 200, answer "5", served by the native engine actor. Records in runs/bench-combined/.

| Benchmark | vLLM | release-farloop | Points | Gate | Prediction | Verdict |
|---|---|---|---|---|---|---|
| GSM8K | 1,270 | 1,270 (96.29%) | 0.00 | pass | 1,264-1,285 | inside |
| MATH-500 | 478 | 483 (96.6%) | +1.0 | pass | 472-486 | inside |
| HumanEval at 32k | 153 | 157 (95.73%) | +2.44 | pass | 151-160 | inside |
| 68 long prompts | 61 | 60 (88.24%, 8 cut off) | -1.47 | **FAIL** | 59-65 | inside |
| HTTP check, each session | | 200 with an answer | | | served (natively) | inside |

Sessions: inkling-ours-release-farloop-1203-180159 (ap-4rI0R9p1H88dYq8qntJnma), he32-ours-release-farloop-1203-181330
(ap-qpZoXgXKR3W4qQVY2CX2kt), trace-ours-release-farloop-1203-182256 (ap-dDmongH0OHI8qxvbzhVD7y); graded
graded-inkling-1203-181335, -182301, -183455.

## The three variants together

| Setting | Turns | Short-first | Far loop | GSM8K | MATH-500 | HumanEval-32k | Long prompts (vLLM 61, pass 61) |
|---|---|---|---|---|---|---|---|
| release-combined (c0e2c9f) | 4 | on | on | 1,274 | 481 | 157 | 60, fail |
| release-turns (33e1117c) | 4 | off | on | 1,274 | 481 | 157 | 59, fail |
| release-farloop (33e1117c) | off | off | on | 1,270 | 483 | 157 | 60, fail |

All three pass GSM8K, MATH-500 and HumanEval at 32k and fail the long prompts by one or two questions. Each of the 10
predictions in this file's table (5 per variant) was inside its range; the pass or fail on the long prompts was not predicted (a coin flip at the
line, as written). The long prompts move with the schedule and between runs (above), and earlier engines on the same 68 scored
58 to 64, so these three results do not separate the settings from each other or from the release (64, one run). The far loop
is the change all three share.

## Hypothesis: is the far loop what fails the long prompts? (the lead asked after both gates; no GPU run for it)

Measured, the 68 long prompts at 32,768 answer tokens, every run graded on the same questions (files below):

| Run | Far loop | Turns, short-first | Right | Cut off at 32,768 | Wrong but finished | Cut off at 100k prompts (of 12) |
|---|---|---|---|---|---|---|
| vLLM nightly (trace-vllm-1203-031835) | | | 61 | 7 | 0 | 5 |
| release 0638c97 (trace-ours-1203-042714) | off | off | 64 | 3 | 1 | 2 |
| release b49eb730 (trace-ours-1203-173923) | off | off | 65 | 2 | 1 | 1 |
| 7ffb099 (trace-ours-1203-071638) | off | off (its own scheduler) | 62 | 5 | 1 | 3 |
| 245ac81 (trace-ours-1203-070018) | off | on | 58 | 8 | 2 | 5 |
| 245ac81 (trace-ours-1203-062547) | on | on | 61 | 6 | 1 | 5 |
| 1b1826d (trace-ours-1203-060111, stopped with 5 unfinished) | on | on | 59 | 4 | 5 | |
| release-combined | on | on | 60 | 8 | 0 | 6 |
| release-turns | on | turns only | 59 | 8 | 1 | 5 |
| release-farloop | on | off | 60 | 8 | 0 | 4 |

- Almost every wrong answer is a reply that ran to the 32,768-token limit (wrong but finished: 0-2 per complete run). The
  score is 68 minus the runaway replies, minus about one.
- Every engine with the far loop had 6-8 runaways (four complete runs); the release path (far loop off, no turns) had 3 and 2.
  But turns without the far loop also had 8, 7ffb099 had 5, and vLLM has 7.
- The far loop changes every long reply and lengthens none on average. Replies both runs finished, paired by question:
  release-farloop against release b49eb730: 59 pairs, 0 of the same length, median length ratio 1.011 (geometric mean
  1.034); against release 0638c97: 0.993 (1.031). The two release runs against each other: 28 of 64 pairs exactly the same
  length, median ratio 1.000 (1.041).
- Hypothesis (not proven): whether a reasoning reply on a 100k prompt runs away past 32,768 tokens is a per-question draw
  that any change of numerics re-rolls (the far loop's summation order, the batch-dependent decode splits under another
  schedule, vLLM's kernels). The release path's 2-3 runaways would then be a low draw, not the far loop's harm: four other
  numerics paths (vLLM, turns without the far loop, the far loop with and without turns) all sit at 6-8. The release path
  itself is nearly reproducible (28 identical lengths), so its two runs are not two independent draws.
- What would decide it (GPU, later): the release path with its numerics perturbed but not its algorithm (for example the
  questions submitted in another order, which changes batch composition and so the decode splits), two or three runs. If its
  runaways rise to about 6-8, the far loop is not the cause; if they stay at 2-3 while every far-loop run stays at 6-8, the
  far loop is.

Graded files: runs/bench-1203/graded-inkling-1203-033252, -043734, -175108, -072845, -071419, -070032, -062434 (main checkout);
runs/bench-combined/graded-inkling-1203-163109, -180132, -183455 (this worktree).

## The decisive test, queued (written 2026-12-03 before it runs; after the launch runs and Inkling v1 run 3)

The release path (setting `release`: far loop off, no decode turns, no short-first) on the 68 long prompts at 32,768 tokens,
three runs with the questions submitted in another order (`trace-ours --setting release --order-seed 1`, `2`, `3`;
runs/bench-combined/run_order_test.sh), one GPU, through arc.gpu_lease. The order changes which requests share each step,
and so the batch-dependent decode splits: the numerics move, the algorithm does not. Engine: this branch's commit with the far
loop off (not the frozen b49eb730), which is one more numerics change of the same kind.

| Number | Prediction (hypothesis: limit hits re-roll with any numerics change) | Wrong if |
|---|---|---|
| Replies that hit 32,768, each run | 4-8 (the far-loop runs had 6-8, vLLM 7) | all three runs at 3 or fewer (then the far loop, not the draw, is the likelier cause) |
| Right answers, each run | 59-64 | all three at 65 or more |
| Wrong but finished, each run | 0-2 | any run above 3 |
| Paired finished replies of the same length as release b49eb730's | at most 10 of about 60 (the order perturbs) | over 30 (the order did not perturb; the test is void) |

## release-farloop on its own serving config: predicted before it runs (2026-12-03, the lead's order after v1 run 3)

The lead: the gates above ran the bench harness's engine sizes (max batch 64, context 131,072; 163,840 for the long prompts),
which under the rule set tonight count for no serving config. Gate release-farloop once on the config the product serves it
with: its own engine block (max batch 32, context 1,048,576, chunk 8,192, memory share 0.9, 7 drafts, prefix cache; far loop
on), the five checks (GSM8K, MATH-500, HumanEval at 32k, the 68 long prompts, the HTTP check at each session's end), each
session recording the setting, the engine commit and the read-back. Harness: main's `setting()` (capture-3/4), which
always runs a setting's whole serving config and checks the worker's read-back key by key (`config_check`);
runs/bench-combined/run_gate_serving.sh. (A first start on 70767ac7, with this lane's own `--serving-config` flag, was
stopped while still waiting for its GPU: its worker read back no engine config.) Why it matters: v1 run 3 measured prompt reading at 82k at 1,269 ms per step with
release and 584 ms with the far loop (attention 1,011.8 against 325.4 ms), and prompt reading is 88% of our forward time on
the fixed benchmark.

| Check | vLLM | Predicted | Wrong if |
|---|---|---|---|
| GSM8K (1,319) | 1,270 | 1,262-1,285 | below 1,260 |
| MATH-500 | 478 | 472-488 | below 468 |
| HumanEval at 32k (164) | 153 | 151-160 | below 149 |
| 68 long prompts | 61 (pass at 61) | 58-64 right, 4-8 replies cut off at 32,768 | outside 56-66 right |
| HTTP check, each session | | 200 with an answer, served by the native engine actor | any session's check fails |
| GSM8K replies against the harness-sized release-farloop session (inkling-ours-release-farloop-1203-180159) | | at least 50 of 1,319 differ in length (32 requests at once, not 64, changes every batch) | fewer than 10 differ |

Pass or fail on the long prompts is not predicted: one question is 1.47 points and the limit-hit count re-rolls with any change
of numerics (above). If it fails there by one or two questions again, the order-seed test runs on this setting (the lead).

### release-farloop on its serving config: the result (one run each, 1166c84b, 2026-12-03 21:42-22:14)

Every session's own record names the engine commit (1166c84bb4d5, from the snapshot) and shows the worker's read-back equal to
the setting's config key by key (config_check ok: context 1,048,576, max batch 32, chunk 8,192, gmu 0.9, 7 drafts, prefix cache);
far loop on, no turns, short-first unset; HTTP check 200 ("5", native engine actor) at the end of each.

| Check | vLLM | release-farloop (serving) | Points | Gate | Prediction | Verdict |
|---|---|---|---|---|---|---|
| GSM8K | 1,270 | 1,270 | 0.00 | pass | 1,262-1,285 | inside |
| MATH-500 | 478 | 483 | +1.0 | pass | 472-488 | inside |
| HumanEval at 32k | 153 | 155 | +1.22 | pass | 151-160 | inside |
| 68 long prompts | 61 | 59 (8 cut off, 1 wrong but finished) | -2.94 | **FAIL** | 58-64, 4-8 cut off | inside |
| HTTP check | | 200 every session | | pass | 200 | inside |
| GSM8K replies differing from the harness-sized session | | 998 of 1,319 (20 flip, same score) | | | at least 50 | inside |

Records: inkling-ours-release-farloop-1203-212142, he32-ours-release-farloop-1203-215506, trace-ours-release-farloop-1203-220433;
graded-inkling-1203-215514, -220439, -221616. The scripts' exit codes before 21:21 were `date`'s (fixed in gate_serving.sh and
run_order_test.sh: each launcher's own code, a failure stops the chain); every verdict here is read from the session records.

## The order-seed test on both arms, serving config: predicted before it runs

The lead: a fail by one or two questions again means running the order-seed test on this setting to separate draws from a real
loss. A loss can only be judged against the other arm under the same config, so both run: release-farloop with question orders
1, 2, 3, then release with orders 1, 2, 3 (runs/bench-combined/run_order_both.sh; each session on the setting's serving config,
config-checked; one GPU).

| Number | Prediction | Wrong if |
|---|---|---|
| release-farloop, right answers per order (and the gate's 59) | 57-62, cut-offs 6-9 | any order at 64 or more |
| release, right answers per order | if limit hits re-roll with any numerics (this lane's hypothesis): 58-64, cut-offs 4-8 | all three at 64 or more with 3 or fewer cut-offs (then the far loop costs questions) |
| Wrong but finished, every run | 0-2 | any run above 3 |

Decision rule, stated now: the far loop counts as a real loss on the long prompts if release's three runs average at least 2.5
questions above release-farloop's four (three orders and the gate) and the two arms' ranges do not overlap; as draws if the
averages are within 1.5; otherwise not settled at this sample (three or four runs per arm).

### The order-seed test: the result (2026-12-03 22:19-23:36, engine 10145cb6, each setting on its own serving config)

Every run's record: config_check ok (the worker's engine equal to the setting's, key by key), engine_commit 10145cb642b0 from
the snapshot, far loop read back on (release-farloop) or unset (release), HTTP check 200; each launcher's own exit code 0.

| Setting | Run | Right of 68 | Cut off at 32,768 | Wrong but finished | Cut off at 100k prompts (of 12) | Graded |
|---|---|---|---|---|---|---|
| release-farloop | the gate | 59 | 8 | 1 | 4 | graded-inkling-1203-221616 |
| release-farloop | order 1 | 57 | 9 | 2 | 6 | graded-inkling-1203-223325 |
| release-farloop | order 2 | 60 | 8 | 0 | 4 | graded-inkling-1203-224732 |
| release-farloop | order 3 | 61 | 7 | 0 | 4 | graded-inkling-1203-225924 |
| release | order 1 | 59 | 9 | 0 | 6 | graded-inkling-1203-231218 |
| release | order 2 | 61 | 6 | 1 | 5 | graded-inkling-1203-232401 |
| release | order 3 | 64 | 4 | 0 | 3 | graded-inkling-1203-233611 |
| vLLM nightly | one run | 61 | 7 | 0 | 5 | runs/bench-1203/graded-inkling-1203-033252 |

- release-farloop: mean 59.25 (s.d. 1.71), range 57-61, 7-9 runaways. release: mean 61.33 (s.d. 2.52), range 59-64, 4-9
  runaways. Difference 2.08 questions (3.1 points), Welch t 1.24 on 4 and 3 runs.
- By the rule written before the runs: not settled (a real loss needed at least 2.5 questions and no overlap; draws, within
  1.5). The ranges overlap; one more question either way in one run moves the verdict.
- What is settled: the same setting on the same engine passes (61, order 3) or fails (57) by the order the questions arrive in;
  release on its serving config also hits 9 runaways (order 1), so the 2-3 at harness sizes were a low draw, as predicted;
  release passes in two of three orders, release-farloop in one of four.
- Predictions: release-farloop 57-62 with 6-9 runaways, all inside; release 58-64, all inside, its runaways 4-8 missed once
  (9, order 1; not past its wrong-if); wrong but finished 0-2, all inside.
- What would settle it: more orders per arm. At the measured spread (s.d. about 2), a 2-question difference needs about 9
  runs per arm to stand at two standard errors; or a quality measure that does not hinge on 68 runaway-prone replies.

## More orders, with vLLM on the same orders: the rule and the sample size, written before the runs (commit b8586a3f, 2026-12-03 23:38)

The lead: the far loop's prompt-reading speedup (82k: 1,269 to 584 ms per step) is worth a few GPU-hours to settle. Runs:
release-farloop and release with question orders 4-9 (six more each, ten per arm with the gate's original order and orders
1-3; release has orders 1-3 only, so nine), and vLLM nightly with orders 1-9 (its original order is the 61). Ours on each
setting's serving config with config_check; vLLM with the reference's own serve arguments (infra/bench/apps.py vllm_inkling,
the run whose 61 the gates compare with), recorded in each session. In parallel on free GPUs, each session starting only when a
GPU is free and no other caller is waiting (behind the host-tier and release-rs work). Scripts: runs/bench-combined/
orders_chain.sh via arc.steps.

Rule (the lead's, stated now): per order k, D_k = farloop_k - vLLM_k in points (one question = 1.4706 points). Over the
orders where both ran (0-9), the one-sided 90% upper confidence bound of the mean difference is mean(D) + t(0.90, n-1) x
sd(D) / sqrt(n). **Real loss** if that bound is below -0.5 points (farloop below vLLM by more than 0.5 points with 90%
confidence); **pass** otherwise. The same rule is reported for release against vLLM, and farloop against release (unpaired
too). The owner decides whether a gate's rule becomes this mean-of-runs rule; until then the one-run results above stand as
recorded.

Sample size: one run's right answers have measured s.d. 1.7-2.5 questions (orders 0-3). Different numerics re-roll which
replies run away, so pairing by order may remove little: take sd(D) about 3 questions (sqrt 2 x 2.1) = 4.4 points. With n = 10
pairs the bound sits t(0.90, 9) = 1.383 x 4.4 / sqrt(10) = 1.9 points above the mean difference: a true mean loss of 2.4
points (1.6 questions) or more is called a loss; the current estimate (farloop 59.25 against vLLM's 61, -2.6 points) is near
that edge, so the result may go either way.

Predictions: release-farloop mean over its ten orders 58.5-60.5; release over nine 59.5-62.5; vLLM over ten 59.5-62.5;
runaways per run 4-10 for every engine (vLLM included); wrong but finished 0-2 per run. Wrong if any engine's mean falls outside
56-64, or vLLM averages 3 or fewer runaways (then its replies are steadier than ours, not just as noisy).

### Main's engine against the frozen release, both on the serving config: predicted before it runs

The sched lane asked whether main's merged engine reads the long prompts lower than the frozen release (b49eb730: 64 and 65
at its gates). Those two ran the harness's sizes (max batch 64, context 163,840); every run on the serving config so far is
main's engine (this branch's release arm: orders 1-5 gave 59, 61, 64, 61, 59, mean 60.8; 97b35a56 gave 62 with the rule off
and 58 with it on, inside that spread, the far-loop arm on the same engine reaching 57). So engine and config are confounded.
Measured, not inferred: the frozen release's engine (checkout autoresearch-claude-fbrun2 at b49eb730, ARC_RESIN_SRC) on the
serving config with question orders 1-3, at lane class; records in runs/bench-combined/frozen/.

| Number | Prediction | Wrong if |
|---|---|---|
| Frozen release, right answers per order (1-3) | 58-64, mean within 2 of main's release arm on the same orders (59, 61, 64) | mean of the three at 64 or more with at most 3 runaways each (then the frozen engine reads the long prompts better than main's) |
| Paired against main's release arm, order by order | differences within +/-3 questions | any order 5 or more apart |
